use anyhow::{Result, anyhow};
use async_trait::async_trait;
use log::{debug, info};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::HashMap;

use crate::apis::{ModelProvider, ModelError, BaseModelProvider};

const OPENAI_API_URL: &str = "https://api.openai.com/v1/chat/completions";

#[derive(Debug, Clone)]
pub struct OpenAIProvider {
    base: BaseModelProvider,
    api_key: String,
    model_name: String,
    params: HashMap<String, JsonValue>,
}

impl OpenAIProvider {
    pub fn new(model_name: String, api_key: String, params: HashMap<String, JsonValue>) -> Result<Self> {
        Ok(Self {
            base: BaseModelProvider::new(model_name.clone()),
            api_key,
            model_name,
            params,
        })
    }

    fn get_temperature(&self) -> f64 {
        self.params
            .get("temperature")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.7)
    }

    fn get_max_tokens(&self) -> Option<u32> {
        self.params
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
    }

    fn get_top_p(&self) -> Option<f64> {
        self.params.get("top_p").and_then(|v| v.as_f64())
    }
}

#[async_trait]
impl ModelProvider for OpenAIProvider {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn supported_modalities(&self) -> Vec<&'static str> {
        if self.model_name.starts_with("gpt-4") && self.model_name.contains("vision") {
            vec!["text", "image"]
        } else {
            vec!["text"]
        }
    }

    async fn build_request(
        &self,
        prompt: &str,
        images: &[String],
        params: &HashMap<String, JsonValue>,
    ) -> Result<JsonValue> {
        let mut messages = vec![];

        // Build message content
        if images.is_empty() {
            messages.push(serde_json::json!({
                "role": "user",
                "content": prompt
            }));
        } else {
            // Multi-modal request with images
            let mut content_parts = vec![
                serde_json::json!({
                    "type": "text",
                    "text": prompt
                })
            ];

            for image in images {
                if image.starts_with("http://") || image.starts_with("https://") {
                    content_parts.push(serde_json::json!({
                        "type": "image_url",
                        "image_url": {
                            "url": image
                        }
                    }));
                } else {
                    // Base64 encoded image
                    content_parts.push(serde_json::json!({
                        "type": "image_url",
                        "image_url": {
                            "url": format!("data:image/jpeg;base64,{}", image)
                        }
                    }));
                }
            }

            messages.push(serde_json::json!({
                "role": "user",
                "content": content_parts
            }));
        }

        let mut request_body = serde_json::json!({
            "model": self.model_name,
            "messages": messages,
            "temperature": self.get_temperature(),
        });

        // Add optional parameters
        if let Some(max_tokens) = self.get_max_tokens() {
            request_body["max_tokens"] = JsonValue::Number(max_tokens.into());
        }

        if let Some(top_p) = self.get_top_p() {
            request_body["top_p"] = JsonValue::Number(
                serde_json::Number::from_f64(top_p).unwrap_or(1.into())
            );
        }

        Ok(request_body)
    }

    async fn execute_with_retries(
        &self,
        request_body: JsonValue,
        params: HashMap<String, JsonValue>,
    ) -> Result<String> {
        self.base.execute_with_retries_impl(|| async {
            self.make_api_call(&request_body, &params).await
        }).await
    }

    async fn make_api_call(&self, request_body: &JsonValue, _params: &HashMap<String, JsonValue>) -> Result<String> {
        debug!("OpenAI API request: {}", serde_json::to_string_pretty(request_body)?);

        let response = self.base.client
            .post(OPENAI_API_URL)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(request_body)
            .send()
            .await?;

        let status = response.status();
        let response_text = response.text().await?;

        if !status.is_success() {
            return Err(anyhow!(ModelError::Api {
                status: status.as_u16(),
                message: response_text,
            }));
        }

        debug!("OpenAI API response: {}", response_text);

        let response_json: OpenAIResponse = serde_json::from_str(&response_text)
            .map_err(|e| anyhow!("Failed to parse OpenAI response: {}", e))?;

        if let Some(choice) = response_json.choices.first() {
            let content = choice.message.content.clone();
            
            // Log token usage if available
            if let Some(usage) = response_json.usage {
                info!(
                    "OpenAI tokens - prompt: {}, completion: {}, total: {}",
                    usage.prompt_tokens.unwrap_or(0),
                    usage.completion_tokens.unwrap_or(0),
                    usage.total_tokens.unwrap_or(0)
                );
            }

            self.process_response(&content)
        } else {
            Err(anyhow!(ModelError::EmptyResponse))
        }
    }
}

#[derive(Debug, Deserialize)]
struct OpenAIResponse {
    choices: Vec<OpenAIChoice>,
    usage: Option<OpenAIUsage>,
}

#[derive(Debug, Deserialize)]
struct OpenAIChoice {
    message: OpenAIMessage,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAIMessage {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct OpenAIUsage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    total_tokens: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_build_request() {
        let mut params = HashMap::new();
        params.insert("temperature".to_string(), JsonValue::Number(0.7.into()));

        let provider = OpenAIProvider::new(
            "gpt-3.5-turbo".to_string(),
            "test-key".to_string(),
            params,
        ).unwrap();

        let request = provider.build_request(
            "Hello, world!",
            &[],
            &HashMap::new(),
        ).await.unwrap();

        assert_eq!(request["model"], "gpt-3.5-turbo");
        assert_eq!(request["temperature"], 0.7);
        assert!(request["messages"].is_array());
    }
}

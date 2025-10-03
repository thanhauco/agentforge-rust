use anyhow::{Result, anyhow};
use async_trait::async_trait;
use log::{debug, info};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::HashMap;

use crate::apis::{ModelProvider, ModelError, BaseModelProvider};

const ANTHROPIC_API_URL: &str = "https://api.anthropic.com/v1/messages";
const ANTHROPIC_VERSION: &str = "2023-06-01";

#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    base: BaseModelProvider,
    api_key: String,
    model_name: String,
    params: HashMap<String, JsonValue>,
}

impl AnthropicProvider {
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
            .unwrap_or(1.0)
    }

    fn get_max_tokens(&self) -> u32 {
        self.params
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(1024)
    }

    fn get_top_p(&self) -> Option<f64> {
        self.params.get("top_p").and_then(|v| v.as_f64())
    }

    fn get_top_k(&self) -> Option<u32> {
        self.params
            .get("top_k")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
    }
}

#[async_trait]
impl ModelProvider for AnthropicProvider {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn supported_modalities(&self) -> Vec<&'static str> {
        if self.model_name.starts_with("claude-3") {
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
        let mut content_parts = vec![];

        // Add images first if present
        if !images.is_empty() {
            for image in images {
                if image.starts_with("http://") || image.starts_with("https://") {
                    // Anthropic doesn't support URLs directly, would need to download
                    return Err(anyhow!("Anthropic API requires base64-encoded images, not URLs"));
                } else {
                    content_parts.push(serde_json::json!({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": image
                        }
                    }));
                }
            }
        }

        // Add text content
        content_parts.push(serde_json::json!({
            "type": "text",
            "text": prompt
        }));

        let mut request_body = serde_json::json!({
            "model": self.model_name,
            "max_tokens": self.get_max_tokens(),
            "messages": [{
                "role": "user",
                "content": content_parts
            }]
        });

        // Add optional parameters
        let temperature = self.get_temperature();
        if temperature != 1.0 {
            request_body["temperature"] = JsonValue::Number(
                serde_json::Number::from_f64(temperature).unwrap_or(1.into())
            );
        }

        if let Some(top_p) = self.get_top_p() {
            request_body["top_p"] = JsonValue::Number(
                serde_json::Number::from_f64(top_p).unwrap_or(1.into())
            );
        }

        if let Some(top_k) = self.get_top_k() {
            request_body["top_k"] = JsonValue::Number(top_k.into());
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
        debug!("Anthropic API request: {}", serde_json::to_string_pretty(request_body)?);

        let response = self.base.client
            .post(ANTHROPIC_API_URL)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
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

        debug!("Anthropic API response: {}", response_text);

        let response_json: AnthropicResponse = serde_json::from_str(&response_text)
            .map_err(|e| anyhow!("Failed to parse Anthropic response: {}", e))?;

        if let Some(content) = response_json.content.first() {
            // Log token usage
            info!(
                "Anthropic tokens - input: {}, output: {}",
                response_json.usage.input_tokens,
                response_json.usage.output_tokens
            );

            self.process_response(&content.text)
        } else {
            Err(anyhow!(ModelError::EmptyResponse))
        }
    }
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    id: String,
    content: Vec<AnthropicContent>,
    usage: AnthropicUsage,
    stop_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AnthropicContent {
    #[serde(rename = "type")]
    content_type: String,
    text: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_build_request() {
        let mut params = HashMap::new();
        params.insert("temperature".to_string(), JsonValue::Number(0.7.into()));
        params.insert("max_tokens".to_string(), JsonValue::Number(2048.into()));

        let provider = AnthropicProvider::new(
            "claude-3-sonnet-20240229".to_string(),
            "test-key".to_string(),
            params,
        ).unwrap();

        let request = provider.build_request(
            "Hello, world!",
            &[],
            &HashMap::new(),
        ).await.unwrap();

        assert_eq!(request["model"], "claude-3-sonnet-20240229");
        assert_eq!(request["max_tokens"], 2048);
        assert!(request["messages"].is_array());
    }
}

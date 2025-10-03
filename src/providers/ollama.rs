use anyhow::{Result, anyhow};
use async_trait::async_trait;
use log::debug;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::HashMap;

use crate::apis::{ModelProvider, ModelError, BaseModelProvider};

const DEFAULT_OLLAMA_URL: &str = "http://localhost:11434/api/generate";

#[derive(Debug, Clone)]
pub struct OllamaProvider {
    base: BaseModelProvider,
    model_name: String,
    params: HashMap<String, JsonValue>,
    endpoint: String,
}

impl OllamaProvider {
    pub fn new(model_name: String, params: HashMap<String, JsonValue>) -> Result<Self> {
        let endpoint = params
            .get("endpoint")
            .and_then(|v| v.as_str())
            .unwrap_or(DEFAULT_OLLAMA_URL)
            .to_string();

        Ok(Self {
            base: BaseModelProvider::new(model_name.clone()),
            model_name,
            params,
            endpoint,
        })
    }

    fn get_temperature(&self) -> f64 {
        self.params
            .get("temperature")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.8)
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
impl ModelProvider for OllamaProvider {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn supported_modalities(&self) -> Vec<&'static str> {
        // Ollama supports vision models like llava
        if self.model_name.contains("llava") || self.model_name.contains("vision") {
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
        let mut request_body = serde_json::json!({
            "model": self.model_name,
            "prompt": prompt,
            "stream": false,
        });

        // Add images if present (for vision models)
        if !images.is_empty() {
            let image_data: Vec<String> = images.iter().map(|img| {
                // Ollama expects base64 encoded images
                if img.starts_with("http://") || img.starts_with("https://") {
                    // Would need to download and encode
                    img.clone()
                } else {
                    img.clone()
                }
            }).collect();
            
            request_body["images"] = JsonValue::Array(
                image_data.into_iter().map(JsonValue::String).collect()
            );
        }

        // Add options
        let mut options = serde_json::json!({
            "temperature": self.get_temperature(),
        });

        if let Some(top_p) = self.get_top_p() {
            options["top_p"] = JsonValue::Number(
                serde_json::Number::from_f64(top_p).unwrap_or(1.into())
            );
        }

        if let Some(top_k) = self.get_top_k() {
            options["top_k"] = JsonValue::Number(top_k.into());
        }

        request_body["options"] = options;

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
        debug!("Ollama API request: {}", serde_json::to_string_pretty(request_body)?);

        let response = self.base.client
            .post(&self.endpoint)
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

        debug!("Ollama API response: {}", response_text);

        let response_json: OllamaResponse = serde_json::from_str(&response_text)
            .map_err(|e| anyhow!("Failed to parse Ollama response: {}", e))?;

        self.process_response(&response_json.response)
    }
}

#[derive(Debug, Deserialize)]
struct OllamaResponse {
    model: String,
    response: String,
    done: bool,
    context: Option<Vec<i32>>,
    total_duration: Option<u64>,
    load_duration: Option<u64>,
    prompt_eval_count: Option<u32>,
    eval_count: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_build_request() {
        let mut params = HashMap::new();
        params.insert("temperature".to_string(), JsonValue::Number(0.7.into()));

        let provider = OllamaProvider::new(
            "llama2".to_string(),
            params,
        ).unwrap();

        let request = provider.build_request(
            "Hello, world!",
            &[],
            &HashMap::new(),
        ).await.unwrap();

        assert_eq!(request["model"], "llama2");
        assert_eq!(request["prompt"], "Hello, world!");
        assert_eq!(request["stream"], false);
    }
}

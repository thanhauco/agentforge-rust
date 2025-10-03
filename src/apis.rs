use anyhow::{Result, anyhow};
use async_trait::async_trait;
use log::{debug, warn};
use serde_json::Value as JsonValue;
use std::collections::HashMap;
use std::time::Duration;
use tokio::time::sleep;

/// Errors that can occur during model generation
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("Rate limit exceeded")]
    RateLimit,
    #[error("API connection error: {0}")]
    Connection(#[from] reqwest::Error),
    #[error("API error: {status} - {message}")]
    Api { status: u16, message: String },
    #[error("Unsupported modality: {0}")]
    UnsupportedModality(String),
    #[error("Empty response from model")]
    EmptyResponse,
    #[error("All retry attempts exhausted")]
    RetryExhausted,
}

/// Model provider trait that all AI APIs must implement
#[async_trait]
pub trait ModelProvider: Send + Sync {
    /// Get the model name
    fn model_name(&self) -> &str;

    /// Get supported modalities (text, image, etc.)
    fn supported_modalities(&self) -> Vec<&'static str> {
        vec!["text"]
    }

    /// Generate a response from the model
    async fn generate(
        &self,
        prompt: &str,
        images: &[String],
        params: HashMap<String, JsonValue>,
    ) -> Result<String> {
        // Validate modalities
        self.validate_modalities(images)?;

        // Build the request
        let request_body = self.build_request(prompt, images, &params).await?;

        // Execute with retries
        self.execute_with_retries(request_body, params).await
    }

    /// Validate that requested modalities are supported
    fn validate_modalities(&self, images: &[String]) -> Result<()> {
        if !images.is_empty() && !self.supported_modalities().contains(&"image") {
            return Err(anyhow!(ModelError::UnsupportedModality(
                format!("{} does not support image input", self.model_name())
            )));
        }
        Ok(())
    }

    /// Build the request body for the API call
    async fn build_request(
        &self,
        prompt: &str,
        images: &[String],
        params: &HashMap<String, JsonValue>,
    ) -> Result<JsonValue>;

    /// Execute the API call with retry logic
    async fn execute_with_retries(
        &self,
        request_body: JsonValue,
        params: HashMap<String, JsonValue>,
    ) -> Result<String>;

    /// Make a single API call
    async fn make_api_call(&self, request_body: &JsonValue, params: &HashMap<String, JsonValue>) -> Result<String>;

    /// Process the API response
    fn process_response(&self, response: &str) -> Result<String> {
        if response.trim().is_empty() {
            return Err(anyhow!(ModelError::EmptyResponse));
        }
        Ok(response.trim().to_string())
    }

    /// Get retry configuration
    fn max_retries(&self) -> u32 { 3 }
    fn base_backoff_ms(&self) -> u64 { 1000 }
}

/// Base implementation with common retry logic
pub struct BaseModelProvider {
    pub model_name: String,
    pub max_retries: u32,
    pub base_backoff_ms: u64,
    pub client: reqwest::Client,
}

impl BaseModelProvider {
    pub fn new(model_name: String) -> Self {
        Self {
            model_name,
            max_retries: 3,
            base_backoff_ms: 1000,
            client: reqwest::Client::new(),
        }
    }

    /// Execute API call with exponential backoff retry logic
    pub async fn execute_with_retries_impl<T, F, Fut>(
        &self,
        operation: T,
    ) -> Result<String>
    where
        T: Fn() -> F,
        F: std::future::Future<Output = Result<String>>,
    {
        let mut attempt = 0;

        loop {
            match operation().await {
                Ok(response) => {
                    debug!("{} - Request succeeded on attempt {}", self.model_name, attempt + 1);
                    return Ok(response);
                }
                Err(err) => {
                    attempt += 1;

                    if attempt >= self.max_retries {
                        warn!("{} - All retry attempts exhausted", self.model_name);
                        return Err(err);
                    }

                    // Check if error is retryable
                    if !self.is_retryable_error(&err) {
                        return Err(err);
                    }

                    let backoff_ms = self.base_backoff_ms * 2_u64.pow(attempt - 1);
                    warn!("{} - Attempt {} failed: {}. Retrying in {}ms...",
                          self.model_name, attempt, err, backoff_ms);

                    sleep(Duration::from_millis(backoff_ms)).await;
                }
            }
        }
    }

    /// Determine if an error is retryable
    fn is_retryable_error(&self, error: &anyhow::Error) -> bool {
        // Check for specific retryable errors
        let error_string = error.to_string().to_lowercase();

        // Rate limiting
        if error_string.contains("rate limit") || error_string.contains("too many requests") {
            return true;
        }

        // Connection errors
        if error_string.contains("connection") || error_string.contains("timeout") {
            return true;
        }

        // Server errors (5xx)
        if let Some(reqwest_error) = error.downcast_ref::<reqwest::Error>() {
            if let Some(status) = reqwest_error.status() {
                return status.is_server_error();
            }
        }

        false
    }
}

/// Common API response structures
#[derive(Debug, serde::Deserialize)]
pub struct ApiResponse {
    pub choices: Vec<Choice>,
    pub usage: Option<Usage>,
}

#[derive(Debug, serde::Deserialize)]
pub struct Choice {
    pub message: Message,
    pub finish_reason: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, serde::Deserialize)]
pub struct Usage {
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
}

/// Image data for multi-modal requests
#[derive(Debug, Clone)]
pub struct ImageData {
    pub format: String,
    pub data: String, // base64 encoded
}

impl ImageData {
    pub fn from_base64(format: &str, data: &str) -> Self {
        Self {
            format: format.to_string(),
            data: data.to_string(),
        }
    }

    pub fn from_url(url: &str) -> Self {
        Self {
            format: "url".to_string(),
            data: url.to_string(),
        }
    }
}

/// Utility functions for API providers
pub mod utils {
    use super::*;

    /// Extract string value from JSON parameters
    pub fn get_string_param(params: &HashMap<String, JsonValue>, key: &str) -> Option<String> {
        params.get(key)?.as_str().map(|s| s.to_string())
    }

    /// Extract float value from JSON parameters
    pub fn get_float_param(params: &HashMap<String, JsonValue>, key: &str) -> Option<f64> {
        params.get(key)?.as_f64()
    }

    /// Extract integer value from JSON parameters
    pub fn get_int_param(params: &HashMap<String, JsonValue>, key: &str) -> Option<i64> {
        params.get(key)?.as_i64()
    }

    /// Extract boolean value from JSON parameters
    pub fn get_bool_param(params: &HashMap<String, JsonValue>, key: &str) -> Option<bool> {
        params.get(key)?.as_bool()
    }

    /// Validate that required parameters are present
    pub fn validate_required_params(
        params: &HashMap<String, JsonValue>,
        required: &[&str],
    ) -> Result<()> {
        for param in required {
            if !params.contains_key(*param) {
                return Err(anyhow!("Required parameter '{}' is missing", param));
            }
        }
        Ok(())
    }

    /// Convert images to API format
    pub fn prepare_images(images: &[String]) -> Result<Vec<ImageData>> {
        let mut prepared = Vec::new();

        for image in images {
            if image.starts_with("http://") || image.starts_with("https://") {
                prepared.push(ImageData::from_url(image));
            } else {
                // Assume base64 format for local images
                // In a real implementation, you'd validate the format
                prepared.push(ImageData::from_base64("image/jpeg", image));
            }
        }

        Ok(prepared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_image_data_from_url() {
        let image = ImageData::from_url("https://example.com/image.jpg");
        assert_eq!(image.format, "url");
        assert_eq!(image.data, "https://example.com/image.jpg");
    }

    #[test]
    fn test_image_data_from_base64() {
        let image = ImageData::from_base64("image/png", "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==");
        assert_eq!(image.format, "image/png");
        assert!(image.data.starts_with("iVBORw0KGgoAAAANSUhEUg"));
    }

    #[test]
    fn test_utils_get_string_param() {
        let mut params = HashMap::new();
        params.insert("model".to_string(), JsonValue::String("gpt-3.5-turbo".to_string()));
        params.insert("temperature".to_string(), JsonValue::Number(0.7.into()));

        assert_eq!(utils::get_string_param(&params, "model"), Some("gpt-3.5-turbo".to_string()));
        assert_eq!(utils::get_string_param(&params, "temperature"), None);
    }
}

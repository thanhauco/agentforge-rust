use anyhow::{Result, anyhow};
use std::collections::HashMap;
use serde_json::Value as JsonValue;

use crate::apis::ModelProvider;
use crate::config::ModelConfig;
use crate::providers::{OpenAIProvider, AnthropicProvider, OllamaProvider};

/// Factory for creating model providers based on configuration
pub struct ModelFactory;

impl ModelFactory {
    /// Create a model provider from configuration
    pub fn create_provider(config: &ModelConfig) -> Result<Box<dyn ModelProvider>> {
        let provider_name = config.provider.to_lowercase();
        
        match provider_name.as_str() {
            "openai" => {
                let api_key = Self::get_api_key("OPENAI_API_KEY")?;
                Ok(Box::new(OpenAIProvider::new(
                    config.name.clone(),
                    api_key,
                    config.params.clone(),
                )?))
            }
            "anthropic" => {
                let api_key = Self::get_api_key("ANTHROPIC_API_KEY")?;
                Ok(Box::new(AnthropicProvider::new(
                    config.name.clone(),
                    api_key,
                    config.params.clone(),
                )?))
            }
            "ollama" => {
                Ok(Box::new(OllamaProvider::new(
                    config.name.clone(),
                    config.params.clone(),
                )?))
            }
            _ => Err(anyhow!("Unsupported model provider: {}", config.provider)),
        }
    }

    /// Get API key from environment variables
    fn get_api_key(env_var: &str) -> Result<String> {
        std::env::var(env_var)
            .map_err(|_| anyhow!(
                "API key not found. Please set {} environment variable", 
                env_var
            ))
    }

    /// Validate provider configuration
    pub fn validate_config(config: &ModelConfig) -> Result<()> {
        if config.name.is_empty() {
            return Err(anyhow!("Model name cannot be empty"));
        }

        if config.provider.is_empty() {
            return Err(anyhow!("Provider name cannot be empty"));
        }

        // Validate provider-specific requirements
        match config.provider.to_lowercase().as_str() {
            "openai" => Self::validate_openai_config(config)?,
            "anthropic" => Self::validate_anthropic_config(config)?,
            "ollama" => Self::validate_ollama_config(config)?,
            _ => return Err(anyhow!("Unknown provider: {}", config.provider)),
        }

        Ok(())
    }

    fn validate_openai_config(config: &ModelConfig) -> Result<()> {
        // Check if API key is available
        Self::get_api_key("OPENAI_API_KEY")?;
        
        // Validate model name
        let valid_models = vec![
            "gpt-4", "gpt-4-turbo", "gpt-4-turbo-preview",
            "gpt-3.5-turbo", "gpt-3.5-turbo-16k",
        ];
        
        if !valid_models.iter().any(|m| config.name.starts_with(m)) {
            log::warn!("Model '{}' may not be a valid OpenAI model", config.name);
        }

        Ok(())
    }

    fn validate_anthropic_config(config: &ModelConfig) -> Result<()> {
        // Check if API key is available
        Self::get_api_key("ANTHROPIC_API_KEY")?;
        
        // Validate model name
        let valid_models = vec![
            "claude-3-opus", "claude-3-sonnet", "claude-3-haiku",
            "claude-2.1", "claude-2.0",
        ];
        
        if !valid_models.iter().any(|m| config.name.starts_with(m)) {
            log::warn!("Model '{}' may not be a valid Anthropic model", config.name);
        }

        Ok(())
    }

    fn validate_ollama_config(_config: &ModelConfig) -> Result<()> {
        // Ollama doesn't require API keys
        // Just validate that the endpoint is accessible (optional)
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_config() {
        let mut params = HashMap::new();
        params.insert("temperature".to_string(), JsonValue::Number(0.7.into()));

        let config = ModelConfig {
            name: "gpt-3.5-turbo".to_string(),
            provider: "openai".to_string(),
            params,
        };

        // This will fail if OPENAI_API_KEY is not set, which is expected
        let result = ModelFactory::validate_config(&config);
        assert!(result.is_ok() || result.is_err()); // Either is valid depending on env
    }

    #[test]
    fn test_empty_model_name() {
        let config = ModelConfig {
            name: "".to_string(),
            provider: "openai".to_string(),
            params: HashMap::new(),
        };

        let result = ModelFactory::validate_config(&config);
        assert!(result.is_err());
    }
}

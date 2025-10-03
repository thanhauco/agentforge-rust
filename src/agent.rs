use anyhow::{Result, anyhow};
use async_trait::async_trait;
use log::{debug, info, warn};
use serde_json::Value as JsonValue;
use std::collections::HashMap;
use std::time::Instant;

use crate::config::{Config, AgentConfig};
use crate::apis::ModelProvider;
use crate::utils::PromptProcessor;
use crate::model_factory::ModelFactory;

/// Core data structure for agent execution
#[derive(Debug, Clone)]
pub struct AgentData {
    pub prompt: Option<HashMap<String, String>>,
    pub result: Option<String>,
    pub output: Option<String>,
    pub parsed_result: Option<JsonValue>,
    pub persona: Option<HashMap<String, JsonValue>>,
    pub images: Vec<String>,
    pub template_data: HashMap<String, JsonValue>,
}

impl Default for AgentData {
    fn default() -> Self {
        Self {
            prompt: None,
            result: None,
            output: None,
            parsed_result: None,
            persona: None,
            images: Vec::new(),
            template_data: HashMap::new(),
        }
    }
}

/// Main agent trait that defines the agent interface
#[async_trait]
pub trait Agent: Send + Sync {
    /// Get the agent name
    fn name(&self) -> &str;

    /// Get the agent configuration
    fn config(&self) -> &AgentConfig;

    /// Get mutable reference to agent data
    fn data_mut(&mut self) -> &mut AgentData;

    /// Get reference to agent data
    fn data(&self) -> &AgentData;

    /// Initialize the agent with configuration
    async fn initialize(&mut self) -> Result<()> {
        let start = Instant::now();
        debug!("Initializing agent: {}", self.name());

        self.load_persona_data().await?;
        self.initialize_data_attributes()?;

        debug!("Agent {} initialized in {:?}", self.name(), start.elapsed());
        Ok(())
    }

    /// Main execution method - runs the complete agent workflow
    async fn run(&mut self, additional_data: Option<HashMap<String, JsonValue>>) -> Result<Option<String>> {
        let start = Instant::now();
        info!("{} - Starting execution...", self.name());

        if let Some(data) = additional_data {
            self.load_data(data).await?;
        }

        // Execute the workflow steps
        self.process_data().await?;
        self.render_prompt().await?;
        self.run_model().await?;
        self.parse_result().await?;
        self.post_process_result().await?;
        self.build_output().await?;

        let duration = start.elapsed();
        info!("{} - Execution completed in {:?}", self.name(), duration);

        Ok(self.data().output.clone())
    }

    /// Load data for the agent execution
    async fn load_data(&mut self, additional_data: HashMap<String, JsonValue>) -> Result<()> {
        debug!("{} - Loading data...", self.name());

        // Update template data with additional data
        self.data_mut().template_data.extend(additional_data);

        // Load any agent-specific data
        self.load_additional_data().await?;

        Ok(())
    }

    /// Process loaded data before prompt generation
    async fn process_data(&mut self) -> Result<()> {
        debug!("{} - Processing data...", self.name());
        // Default implementation does nothing
        // Subclasses can override for custom processing
        Ok(())
    }

    /// Render prompts with current template data
    async fn render_prompt(&mut self) -> Result<()> {
        debug!("{} - Rendering prompts...", self.name());

        let prompt_processor = PromptProcessor::new()?;
        let rendered_prompts = prompt_processor.render_prompts(
            &self.config().prompts,
            &self.data().template_data,
        )?;

        self.data_mut().prompt = Some(rendered_prompts);
        Ok(())
    }

    /// Execute the model with rendered prompts
    async fn run_model(&mut self) -> Result<()> {
        debug!("{} - Running model...", self.name());

        let config = self.config();
        let system_settings = config.settings.system;

        // Check if in debug mode with simulated response
        if system_settings.debug.mode {
            if let Some(simulated) = &system_settings.debug.simulated_response {
                self.data_mut().result = Some(simulated.clone());
                return Ok(());
            }
        }

        // Get the primary prompt (assuming first prompt is main)
        let prompt_text = self.data().prompt
            .as_ref()
            .and_then(|prompts| prompts.values().next())
            .ok_or_else(|| anyhow!("No prompt available for execution"))?;

        // Build model parameters
        let mut params = self.build_model_params().await?;

        // Execute model
        let model = self.get_model().await?;
        let result = model.generate(prompt_text, &self.data().images, params).await?;

        self.data_mut().result = Some(result);
        Ok(())
    }

    /// Parse the model result
    async fn parse_result(&mut self) -> Result<()> {
        debug!("{} - Parsing result...", self.name());

        if let Some(result) = &self.data().result {
            let parsing_processor = ParsingProcessor::new();
            let parsed = parsing_processor.parse_by_format(
                result,
                self.config().parse_response_as.as_deref(),
            )?;

            self.data_mut().parsed_result = Some(parsed);
        }

        Ok(())
    }

    /// Post-process the parsed result
    async fn post_process_result(&mut self) -> Result<()> {
        debug!("{} - Post-processing result...", self.name());
        // Default implementation does nothing
        // Subclasses can override for custom post-processing
        Ok(())
    }

    /// Build the final output
    async fn build_output(&mut self) -> Result<()> {
        debug!("{} - Building output...", self.name());

        // Default: output is the parsed result
        if let Some(parsed) = &self.data().parsed_result {
            self.data_mut().output = Some(serde_json::to_string_pretty(parsed)?);
        } else if let Some(result) = &self.data().result {
            self.data_mut().output = Some(result.clone());
        }

        Ok(())
    }

    /// Load persona data if enabled
    async fn load_persona_data(&mut self) -> Result<()> {
        let config = self.config();
        if !config.settings.system.persona.enabled || config.persona.is_none() {
            return Ok(());
        }

        if let Some(persona_data) = &config.persona {
            let mut persona_map = HashMap::new();
            for (key, value) in persona_data {
                persona_map.insert(key.clone(), value.clone());
            }

            self.data_mut().persona = Some(persona_map.clone());
            self.data_mut().template_data.insert("persona".to_string(), JsonValue::Object(
                persona_map.into_iter().collect()
            ));
        }

        debug!("{} - Persona data loaded", self.name());
        Ok(())
    }

    /// Load additional agent-specific data
    async fn load_additional_data(&mut self) -> Result<()> {
        // Default implementation does nothing
        // Subclasses can override to load custom data
        Ok(())
    }

    /// Initialize data attributes
    fn initialize_data_attributes(&mut self) -> Result<()> {
        *self.data_mut() = AgentData::default();
        Ok(())
    }

    /// Build model parameters for execution
    async fn build_model_params(&mut self) -> Result<HashMap<String, JsonValue>> {
        let mut params = self.config().params.clone();

        // Add agent name
        params.insert("agent_name".to_string(), JsonValue::String(self.name().to_string()));

        // Add images if present
        if !self.data().images.is_empty() {
            let images_array: Vec<JsonValue> = self.data().images
                .iter()
                .map(|img| JsonValue::String(img.clone()))
                .collect();
            params.insert("images".to_string(), JsonValue::Array(images_array));
        }

        Ok(params)
    }

    /// Get the model provider for this agent
    async fn get_model(&self) -> Result<Box<dyn ModelProvider>> {
        // This would be implemented by concrete agent types
        // For now, return an error as this is the base trait
        Err(anyhow!("Model provider not implemented for base Agent trait"))
    }
}

/// Parsing processor for handling model responses
pub struct ParsingProcessor {
    // Could include format-specific parsers
}

impl ParsingProcessor {
    pub fn new() -> Self {
        Self {}
    }

    /// Parse result based on specified format
    pub fn parse_by_format(&self, result: &str, format: Option<&str>) -> Result<JsonValue> {
        match format {
            Some("json") | None => {
                // Try to parse as JSON first
                match serde_json::from_str::<JsonValue>(result) {
                    Ok(json) => Ok(json),
                    Err(_) => {
                        // If JSON parsing fails, return as string
                        Ok(JsonValue::String(result.to_string()))
                    }
                }
            }
            Some("text") => Ok(JsonValue::String(result.to_string())),
            Some("yaml") => {
                match serde_yaml::from_str::<JsonValue>(result) {
                    Ok(yaml) => Ok(yaml),
                    Err(_) => Ok(JsonValue::String(result.to_string())),
                }
            }
            Some(format) => {
                warn!("Unsupported parse format: {}", format);
                Ok(JsonValue::String(result.to_string()))
            }
        }
    }
}

impl Default for ParsingProcessor {
    fn default() -> Self {
        Self::new()
    }
}

/// Base agent implementation
pub struct BaseAgent {
    name: String,
    config: AgentConfig,
    data: AgentData,
}

impl BaseAgent {
    pub fn new(name: String, config: AgentConfig) -> Self {
        Self {
            name,
            config,
            data: AgentData::default(),
        }
    }
}

#[async_trait]
impl Agent for BaseAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn config(&self) -> &AgentConfig {
        &self.config
    }

    fn data_mut(&mut self) -> &mut AgentData {
        &mut self.data
    }

    fn data(&self) -> &AgentData {
        &self.data
    }

    async fn get_model(&self) -> Result<Box<dyn ModelProvider>> {
        // Use the model factory to create the appropriate provider
        ModelFactory::create_provider(&self.config.model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AgentConfig, ModelConfig, SystemSettings};

    #[tokio::test]
    async fn test_base_agent_creation() {
        let mut prompts = HashMap::new();
        prompts.insert("main".to_string(), "Hello {user.name}!".to_string());

        let mut params = HashMap::new();
        params.insert("temperature".to_string(), JsonValue::Number(0.7.into()));

        let agent_config = AgentConfig {
            name: "test_agent".to_string(),
            settings: SystemSettings::default(),
            model: ModelConfig {
                name: "gpt-3.5-turbo".to_string(),
                provider: "openai".to_string(),
                params: HashMap::new(),
            },
            prompts,
            persona: None,
            params,
            parse_response_as: Some("json".to_string()),
        };

        let mut agent = BaseAgent::new("test_agent".to_string(), agent_config);
        assert_eq!(agent.name(), "test_agent");

        let mut test_data = HashMap::new();
        test_data.insert("user".to_string(), JsonValue::Object({
            let mut user = serde_json::Map::new();
            user.insert("name".to_string(), JsonValue::String("Alice".to_string()));
            user
        }.into_iter().collect()));

        agent.load_data(test_data).await.unwrap();
        assert!(agent.data().template_data.contains_key("user"));
    }
}

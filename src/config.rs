use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use anyhow::{Result, anyhow};
use log::{debug, warn};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemSettings {
    pub debug: DebugSettings,
    pub persona: PersonaSettings,
    pub misc: MiscSettings,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugSettings {
    pub mode: bool,
    pub simulated_response: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonaSettings {
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiscSettings {
    pub on_the_fly: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    pub name: String,
    pub settings: SystemSettings,
    pub model: ModelConfig,
    pub prompts: HashMap<String, String>,
    pub persona: Option<HashMap<String, serde_yaml::Value>>,
    pub params: HashMap<String, serde_yaml::Value>,
    #[serde(rename = "parse_response_as")]
    pub parse_response_as: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    pub provider: String,
    pub params: HashMap<String, serde_yaml::Value>,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub project_root: PathBuf,
    pub config_path: PathBuf,
    pub agents: HashMap<String, AgentConfig>,
    pub system: SystemSettings,
}

impl Config {
    pub fn new(config_path: &str) -> Result<Self> {
        let project_root = Self::find_project_root()?;
        let config_path = project_root.join(config_path);

        if !config_path.exists() {
            return Err(anyhow!("Configuration directory not found: {}", config_path.display()));
        }

        let mut config = Self {
            project_root,
            config_path,
            agents: HashMap::new(),
            system: SystemSettings {
                debug: DebugSettings {
                    mode: false,
                    simulated_response: None,
                },
                persona: PersonaSettings {
                    enabled: false,
                },
                misc: MiscSettings {
                    on_the_fly: false,
                },
            },
        };

        config.load_all_configurations()?;
        Ok(config)
    }

    fn find_project_root() -> Result<PathBuf> {
        let current_dir = std::env::current_dir()?;

        for ancestor in current_dir.ancestors() {
            let agentforge_dir = ancestor.join(".agentforge");
            if agentforge_dir.is_dir() {
                debug!("Found .agentforge directory at: {}", ancestor.display());
                return Ok(ancestor.to_path_buf());
            }
        }

        Err(anyhow!("No .agentforge directory found in current directory or parents"))
    }

    fn load_all_configurations(&mut self) -> Result<()> {
        // Load system configuration
        let system_config_path = self.config_path.join("system.yaml");
        if system_config_path.exists() {
            let content: serde_yaml::Value = self.load_yaml_file(&system_config_path)?;
            if let Some(system) = content.get("system") {
                self.system = serde_yaml::from_value(system.clone())?;
            }
        }

        // Load agent configurations
        let agents_dir = self.config_path.join("agents");
        if agents_dir.exists() {
            self.load_agent_configs(&agents_dir)?;
        }

        Ok(())
    }

    fn load_agent_configs(&mut self, agents_dir: &Path) -> Result<()> {
        for entry in std::fs::read_dir(agents_dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.extension().and_then(|s| s.to_str()) == Some("yaml") {
                if let Some(agent_name) = path.file_stem().and_then(|s| s.to_str()) {
                    let content: serde_yaml::Value = self.load_yaml_file(&path)?;
                    let agent_config: AgentConfig = serde_yaml::from_value(content)?;

                    self.agents.insert(agent_name.to_string(), agent_config);
                    debug!("Loaded agent configuration: {}", agent_name);
                }
            }
        }

        Ok(())
    }

    fn load_yaml_file<P: AsRef<Path>>(&self, path: P) -> Result<serde_yaml::Value> {
        let content = std::fs::read_to_string(path)?;
        let value: serde_yaml::Value = serde_yaml::from_str(&content)?;
        Ok(value)
    }

    pub fn load_agent_data(&self, agent_name: &str) -> Result<AgentConfig> {
        match self.agents.get(agent_name) {
            Some(config) => Ok(config.clone()),
            None => Err(anyhow!("Agent '{}' not found in configuration", agent_name)),
        }
    }

    pub fn get_agent_config(&self, agent_name: &str) -> Result<&AgentConfig> {
        match self.agents.get(agent_name) {
            Some(config) => Ok(config),
            None => Err(anyhow!("Agent '{}' not found in configuration", agent_name)),
        }
    }

    pub fn list_agents(&self) -> Vec<&String> {
        self.agents.keys().collect()
    }

    pub fn get_model_config(&self, model_name: &str) -> Result<ModelConfig> {
        for agent_config in self.agents.values() {
            if agent_config.model.name == model_name {
                return Ok(agent_config.model.clone());
            }
        }
        Err(anyhow!("Model '{}' not found in any agent configuration", model_name))
    }

    pub fn get_system_settings(&self) -> &SystemSettings {
        &self.system
    }

    pub fn is_debug_mode(&self) -> bool {
        self.system.debug.mode
    }

    pub fn get_simulated_response(&self) -> Option<&str> {
        self.system.debug.simulated_response.as_deref()
    }

    pub fn save_config(&self) -> Result<()> {
        // Implementation for saving configuration changes
        // This would write back to YAML files
        Ok(())
    }

    pub fn validate_config(&self) -> Result<Vec<String>> {
        let mut errors = Vec::new();

        // Validate all agent configurations
        for (name, config) in &self.agents {
            if let Err(e) = self.validate_agent_config(config) {
                errors.push(format!("Agent '{}': {}", name, e));
            }
        }

        Ok(errors)
    }

    fn validate_agent_config(&self, config: &AgentConfig) -> Result<()> {
        // Validate required fields
        if config.name.is_empty() {
            return Err(anyhow!("Agent name cannot be empty"));
        }

        if config.model.name.is_empty() {
            return Err(anyhow!("Model name cannot be empty"));
        }

        if config.prompts.is_empty() {
            return Err(anyhow!("Agent must have at least one prompt template"));
        }

        // Validate model parameters
        if let Some(params) = config.params.get("temperature") {
            if let Some(temp) = params.as_f64() {
                if !(0.0..=2.0).contains(&temp) {
                    return Err(anyhow!("Temperature must be between 0.0 and 2.0"));
                }
            }
        }

        Ok(())
    }
}

impl Default for SystemSettings {
    fn default() -> Self {
        Self {
            debug: DebugSettings {
                mode: false,
                simulated_response: None,
            },
            persona: PersonaSettings {
                enabled: false,
            },
            misc: MiscSettings {
                on_the_fly: false,
            },
        }
    }
}

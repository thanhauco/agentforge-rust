use anyhow::Result;
use log::{debug, info};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::RwLock;

/// Agent registry for managing available agents
#[derive(Default)]
pub struct AgentRegistry {
    agents: HashMap<String, Box<dyn crate::agent::Agent>>,
}

impl AgentRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_agent(&mut self, agent: Box<dyn crate::agent::Agent>) {
        let name = agent.name().to_string();
        info!("Registering agent: {}", name);
        self.agents.insert(name, agent);
    }

    pub fn get_agent(&self, name: &str) -> Option<&dyn crate::agent::Agent> {
        self.agents.get(name).map(|a| a.as_ref())
    }

    pub fn get_agent_mut(&mut self, name: &str) -> Option<&mut dyn crate::agent::Agent> {
        self.agents.get_mut(name).map(|a| a.as_mut())
    }

    pub fn list_agents(&self) -> Vec<&String> {
        self.agents.keys().collect()
    }

    pub fn agent_count(&self) -> usize {
        self.agents.len()
    }
}

/// Memory manager for conversation tracking
pub struct MemoryManager {
    conversations: Arc<RwLock<HashMap<String, Conversation>>>,
}

impl MemoryManager {
    pub fn new() -> Self {
        Self {
            conversations: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub async fn store_conversation(&self, id: String, conversation: Conversation) -> Result<()> {
        let mut conversations = self.conversations.write().await;
        conversations.insert(id, conversation);
        Ok(())
    }

    pub async fn get_conversation(&self, id: &str) -> Option<Conversation> {
        let conversations = self.conversations.read().await;
        conversations.get(id).cloned()
    }

    pub async fn list_conversations(&self) -> Vec<String> {
        let conversations = self.conversations.read().await;
        conversations.keys().cloned().collect()
    }
}

impl Default for MemoryManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Represents a conversation with memory
#[derive(Debug, Clone)]
pub struct Conversation {
    pub id: String,
    pub messages: Vec<Message>,
    pub metadata: HashMap<String, String>,
    pub created_at: chrono::DateTime<chrono::Utc>,
    pub updated_at: chrono::DateTime<chrono::Utc>,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String, // "user", "assistant", "system"
    pub content: String,
    pub timestamp: chrono::DateTime<chrono::Utc>,
}

impl Conversation {
    pub fn new(id: String) -> Self {
        let now = chrono::Utc::now();
        Self {
            id,
            messages: Vec::new(),
            metadata: HashMap::new(),
            created_at: now,
            updated_at: now,
        }
    }

    pub fn add_message(&mut self, role: String, content: String) {
        let message = Message {
            role,
            content,
            timestamp: chrono::Utc::now(),
        };
        self.messages.push(message);
        self.updated_at = chrono::Utc::now();
    }

    pub fn get_messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn get_context_window(&self, max_messages: usize) -> Vec<&Message> {
        let start = if self.messages.len() > max_messages {
            self.messages.len() - max_messages
        } else {
            0
        };
        self.messages[start..].iter().collect()
    }
}

/// Trail recorder for tracking agent execution history
pub struct TrailRecorder {
    trails: Arc<RwLock<Vec<ExecutionTrail>>>,
}

impl TrailRecorder {
    pub fn new() -> Self {
        Self {
            trails: Arc::new(RwLock::new(Vec::new())),
        }
    }

    pub async fn record_execution(&self, trail: ExecutionTrail) -> Result<()> {
        let mut trails = self.trails.write().await;
        trails.push(trail);
        Ok(())
    }

    pub async fn get_recent_trails(&self, limit: usize) -> Vec<ExecutionTrail> {
        let trails = self.trails.read().await;
        let start = if trails.len() > limit { trails.len() - limit } else { 0 };
        trails[start..].to_vec()
    }

    pub async fn get_agent_trails(&self, agent_name: &str) -> Vec<ExecutionTrail> {
        let trails = self.trails.read().await;
        trails
            .iter()
            .filter(|trail| trail.agent_name == agent_name)
            .cloned()
            .collect()
    }
}

impl Default for TrailRecorder {
    fn default() -> Self {
        Self::new()
    }
}

/// Represents a single agent execution trail
#[derive(Debug, Clone)]
pub struct ExecutionTrail {
    pub id: String,
    pub agent_name: String,
    pub start_time: chrono::DateTime<chrono::Utc>,
    pub end_time: Option<chrono::DateTime<chrono::Utc>>,
    pub duration_ms: Option<u64>,
    pub success: bool,
    pub error_message: Option<String>,
    pub input_data: HashMap<String, serde_json::Value>,
    pub output_data: Option<serde_json::Value>,
}

impl ExecutionTrail {
    pub fn new(agent_name: String, input_data: HashMap<String, serde_json::Value>) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            agent_name,
            start_time: chrono::Utc::now(),
            end_time: None,
            duration_ms: None,
            success: false,
            error_message: None,
            input_data,
            output_data: None,
        }
    }

    pub fn complete_success(mut self, output_data: serde_json::Value) -> Self {
        let end_time = chrono::Utc::now();
        let duration = (end_time - self.start_time).num_milliseconds() as u64;

        self.end_time = Some(end_time);
        self.duration_ms = Some(duration);
        self.success = true;
        self.output_data = Some(output_data);
        self
    }

    pub fn complete_error(mut self, error: String) -> Self {
        let end_time = chrono::Utc::now();
        let duration = (end_time - self.start_time).num_milliseconds() as u64;

        self.end_time = Some(end_time);
        self.duration_ms = Some(duration);
        self.success = false;
        self.error_message = Some(error);
        self
    }
}

/// Configuration utilities
pub mod config_utils {
    use super::*;

    /// Find the project root by looking for .agentforge directory
    pub fn find_project_root() -> Result<std::path::PathBuf> {
        let current_dir = std::env::current_dir()?;

        for ancestor in current_dir.ancestors() {
            let agentforge_dir = ancestor.join(".agentforge");
            if agentforge_dir.is_dir() {
                debug!("Found .agentforge directory at: {}", ancestor.display());
                return Ok(ancestor.to_path_buf());
            }
        }

        anyhow::bail!("No .agentforge directory found in current directory or parents");
    }

    /// Load YAML configuration file
    pub fn load_yaml_file<P: AsRef<Path>>(path: P) -> Result<serde_yaml::Value> {
        let content = std::fs::read_to_string(path)?;
        let value: serde_yaml::Value = serde_yaml::from_str(&content)?;
        Ok(value)
    }

    /// Save YAML configuration file
    pub fn save_yaml_file<P: AsRef<Path>>(path: P, data: &serde_yaml::Value) -> Result<()> {
        let yaml_string = serde_yaml::to_string(data)?;
        std::fs::write(path, yaml_string)?;
        Ok(())
    }
}

/// Transition resolver for handling agent state transitions
pub struct TransitionResolver {
    transitions: HashMap<String, Vec<TransitionRule>>,
}

impl TransitionResolver {
    pub fn new() -> Self {
        Self {
            transitions: HashMap::new(),
        }
    }

    pub fn add_transition(&mut self, from_state: String, rule: TransitionRule) {
        self.transitions.entry(from_state).or_insert_with(Vec::new).push(rule);
    }

    pub fn resolve_transition(&self, current_state: &str, context: &HashMap<String, serde_json::Value>) -> Option<String> {
        if let Some(rules) = self.transitions.get(current_state) {
            for rule in rules {
                if rule.evaluate_condition(context) {
                    return Some(rule.target_state.clone());
                }
            }
        }
        None
    }
}

#[derive(Debug, Clone)]
pub struct TransitionRule {
    pub condition: String, // Simple expression like "confidence > 0.8"
    pub target_state: String,
}

impl TransitionRule {
    pub fn new(condition: String, target_state: String) -> Self {
        Self {
            condition,
            target_state,
        }
    }

    pub fn evaluate_condition(&self, _context: &HashMap<String, serde_json::Value>) -> bool {
        // Simple condition evaluation
        // In a full implementation, this would parse and evaluate expressions
        // For now, just return true as a placeholder
        true
    }
}

impl Default for TransitionResolver {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_conversation_creation() {
        let mut conversation = Conversation::new("test_id".to_string());
        assert_eq!(conversation.id, "test_id");
        assert!(conversation.messages.is_empty());
        assert!(conversation.created_at <= chrono::Utc::now());
    }

    #[test]
    fn test_conversation_add_message() {
        let mut conversation = Conversation::new("test_id".to_string());
        conversation.add_message("user".to_string(), "Hello".to_string());

        assert_eq!(conversation.messages.len(), 1);
        assert_eq!(conversation.messages[0].role, "user");
        assert_eq!(conversation.messages[0].content, "Hello");
    }

    #[test]
    fn test_execution_trail() {
        let input_data = HashMap::new();
        let mut trail = ExecutionTrail::new("test_agent".to_string(), input_data);

        assert_eq!(trail.agent_name, "test_agent");
        assert!(trail.success == false);
        assert!(trail.end_time.is_none());

        let output_data = serde_json::json!({"result": "success"});
        trail = trail.complete_success(output_data);

        assert!(trail.success);
        assert!(trail.end_time.is_some());
        assert!(trail.duration_ms.is_some());
    }
}

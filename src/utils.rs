use anyhow::{Result, anyhow};
use log::{debug, warn};
use regex::Regex;
use serde_json::Value as JsonValue;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct PromptProcessor {
    variable_pattern: Regex,
}

impl PromptProcessor {
    pub fn new() -> Result<Self> {
        // Pattern to match {variable} or {variable.nested.key} format
        let pattern = Regex::new(r"\{([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\}")?;

        Ok(Self {
            variable_pattern: pattern,
        })
    }

    /// Extract all variable names from a prompt template
    pub fn extract_prompt_variables(&self, template: &str) -> Vec<String> {
        self.variable_pattern
            .captures_iter(template)
            .filter_map(|cap| cap.get(1).map(|m| m.as_str().to_string()))
            .collect()
    }

    /// Check if all required variables in template have non-empty values in data
    pub fn validate_template_data(&self, template: &str, data: &HashMap<String, JsonValue>) -> Result<()> {
        let required_vars = self.extract_prompt_variables(template);

        if required_vars.is_empty() {
            return Ok(()); // No variables to validate
        }

        for var in &required_vars {
            let value = self.get_nested_value(data, var);
            if value.is_none() || self.is_empty_value(value.as_ref().unwrap()) {
                return Err(anyhow!("Required variable '{}' not found or empty in template data", var));
            }
        }

        Ok(())
    }

    /// Render prompt template with data, replacing {variable} placeholders
    pub fn render_prompt(&self, template: &str, data: &HashMap<String, JsonValue>) -> Result<String> {
        // First validate that all required variables are present
        self.validate_template_data(template, data)?;

        let mut rendered = template.to_string();

        // Extract variables in reverse order to handle nested replacements correctly
        let mut variables = self.extract_prompt_variables(template);
        variables.sort_by(|a, b| b.len().cmp(&a.len())); // Process longer variables first

        for var in variables {
            if let Some(value) = self.get_nested_value(data, &var) {
                let replacement = self.value_to_string(&value);
                let placeholder = format!("{{{}}}", var);
                rendered = rendered.replace(&placeholder, &replacement);
            }
        }

        Ok(rendered)
    }

    /// Render multiple prompt templates
    pub fn render_prompts(&self, templates: &HashMap<String, String>, data: &HashMap<String, JsonValue>) -> Result<HashMap<String, String>> {
        let mut rendered = HashMap::new();

        for (key, template) in templates {
            match self.render_prompt(template, data) {
                Ok(result) => {
                    rendered.insert(key.clone(), result);
                }
                Err(e) => {
                    warn!("Failed to render prompt '{}': {}", key, e);
                    // Continue with other templates even if one fails
                }
            }
        }

        Ok(rendered)
    }

    /// Get nested value from data using dot notation (e.g., "user.name")
    fn get_nested_value<'a>(&self, data: &'a HashMap<String, JsonValue>, path: &str) -> Option<&'a JsonValue> {
        let keys: Vec<&str> = path.split('.').collect();
        let mut current = data.get(keys[0])?;

        for key in &keys[1..] {
            match current {
                JsonValue::Object(obj) => {
                    current = obj.get(*key)?;
                }
                _ => return None,
            }
        }

        Some(current)
    }

    /// Convert JSON value to string representation
    fn value_to_string(&self, value: &JsonValue) -> String {
        match value {
            JsonValue::String(s) => s.clone(),
            JsonValue::Number(n) => n.to_string(),
            JsonValue::Bool(b) => b.to_string(),
            JsonValue::Null => "null".to_string(),
            JsonValue::Array(arr) => {
                let items: Vec<String> = arr.iter().map(|v| self.value_to_string(v)).collect();
                format!("[{}]", items.join(", "))
            }
            JsonValue::Object(obj) => {
                let pairs: Vec<String> = obj.iter()
                    .map(|(k, v)| format!("{}: {}", k, self.value_to_string(v)))
                    .collect();
                format!("{{{}}}", pairs.join(", "))
            }
        }
    }

    /// Check if a JSON value is considered empty
    fn is_empty_value(&self, value: &JsonValue) -> bool {
        match value {
            JsonValue::String(s) => s.is_empty(),
            JsonValue::Array(arr) => arr.is_empty(),
            JsonValue::Object(obj) => obj.is_empty(),
            JsonValue::Null => true,
            _ => false, // Numbers and booleans are never empty
        }
    }
}

impl Default for PromptProcessor {
    fn default() -> Self {
        Self::new().expect("Failed to create PromptProcessor with default regex pattern")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_variables() {
        let processor = PromptProcessor::new().unwrap();
        let template = "Hello {user.name}, your age is {user.age} and you have {item.count} items.";

        let variables = processor.extract_prompt_variables(template);
        assert_eq!(variables.len(), 3);
        assert!(variables.contains(&"user.name".to_string()));
        assert!(variables.contains(&"user.age".to_string()));
        assert!(variables.contains(&"item.count".to_string()));
    }

    #[test]
    fn test_render_prompt() {
        let processor = PromptProcessor::new().unwrap();
        let template = "Hello {user.name}, you are {user.age} years old.";

        let mut data = HashMap::new();
        let mut user_data = HashMap::new();
        user_data.insert("name".to_string(), JsonValue::String("Alice".to_string()));
        user_data.insert("age".to_string(), JsonValue::Number(30.into()));
        data.insert("user".to_string(), JsonValue::Object(user_data));

        let result = processor.render_prompt(template, &data).unwrap();
        assert_eq!(result, "Hello Alice, you are 30 years old.");
    }

    #[test]
    fn test_validate_template_data() {
        let processor = PromptProcessor::new().unwrap();
        let template = "Hello {user.name}, you are {user.age} years old.";

        let mut data = HashMap::new();
        let mut user_data = HashMap::new();
        user_data.insert("name".to_string(), JsonValue::String("Alice".to_string()));
        user_data.insert("age".to_string(), JsonValue::Number(30.into()));
        data.insert("user".to_string(), JsonValue::Object(user_data));

        // Should pass validation
        assert!(processor.validate_template_data(template, &data).is_ok());

        // Should fail if missing required variable
        let incomplete_data = HashMap::new(); // Missing user data
        assert!(processor.validate_template_data(template, &incomplete_data).is_err());
    }
}

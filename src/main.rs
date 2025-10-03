use anyhow::Result;
use clap::Parser;
use log::{info, error};
use std::collections::HashMap;

mod agent;
mod apis;
mod config;
mod core;
mod utils;

use agent::{Agent, BaseAgent};
use config::Config;
use core::{AgentRegistry, MemoryManager, TrailRecorder};

#[derive(Parser)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Agent name to run
    #[arg(short, long)]
    agent: Option<String>,

    /// Configuration file path
    #[arg(short, long, default_value = ".agentforge")]
    config: String,

    /// Enable debug logging
    #[arg(short, long)]
    debug: bool,

    /// List available agents
    #[arg(short, long)]
    list: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    // Initialize logging
    let log_level = if args.debug { "debug" } else { "info" };
    env_logger::Builder::from_default_env()
        .filter_level(log_level.parse()?)
        .init();

    info!("🚀 Starting AgentForge Rust v{}", env!("CARGO_PKG_VERSION"));

    // Load configuration
    let config = match Config::new(&args.config) {
        Ok(config) => config,
        Err(e) => {
            error!("Failed to load configuration: {}", e);
            std::process::exit(1);
        }
    };

    // Validate configuration
    if let Err(validation_errors) = config.validate_config() {
        if !validation_errors.is_empty() {
            error!("Configuration validation failed:");
            for err in validation_errors {
                error!("  - {}", err);
            }
            std::process::exit(1);
        }
    }

    // Initialize core systems
    let mut registry = AgentRegistry::new();
    let memory_manager = MemoryManager::new();
    let trail_recorder = TrailRecorder::new();

    // Register available agents
    register_available_agents(&config, &mut registry).await?;

    // Handle different commands
    if args.list {
        list_available_agents(&registry);
        return Ok(());
    }

    if let Some(agent_name) = args.agent {
        // Run specific agent
        match run_agent(&agent_name, &config, &registry, &memory_manager, &trail_recorder).await {
            Ok(output) => {
                println!("Agent '{}' completed successfully!", agent_name);
                if let Some(result) = output {
                    println!("Output: {}", result);
                }
            }
            Err(e) => {
                error!("Agent '{}' failed: {}", agent_name, e);
                std::process::exit(1);
            }
        }
    } else {
        info!("No agent specified. Use --agent to run a specific agent, or --list to see available agents.");
        list_available_agents(&registry);
    }

    Ok(())
}

async fn register_available_agents(
    config: &Config,
    registry: &mut AgentRegistry,
) -> Result<()> {
    for agent_name in config.list_agents() {
        if let Ok(agent_config) = config.get_agent_config(agent_name) {
            let agent = BaseAgent::new(agent_name.clone(), agent_config.clone());
            registry.register_agent(Box::new(agent));
            info!("✅ Registered agent: {}", agent_name);
        }
    }

    info!("📋 Registered {} agents", registry.agent_count());
    Ok(())
}

fn list_available_agents(registry: &AgentRegistry) {
    let agents = registry.list_agents();
    if agents.is_empty() {
        println!("No agents available. Check your configuration.");
    } else {
        println!("Available agents:");
        for agent_name in agents {
            println!("  - {}", agent_name);
        }
    }
}

async fn run_agent(
    agent_name: &str,
    config: &Config,
    registry: &AgentRegistry,
    memory_manager: &MemoryManager,
    trail_recorder: &TrailRecorder,
) -> Result<Option<String>> {
    // Get agent from registry
    let mut agent = match registry.get_agent(agent_name) {
        Some(agent) => {
            info!("🔍 Found agent: {}", agent_name);
            // We need to create a concrete instance for execution
            // This is a simplified version - in practice, we'd have concrete agent implementations
            let agent_config = config.get_agent_config(agent_name)?.clone();
            BaseAgent::new(agent_name.to_string(), agent_config)
        }
        None => {
            return Err(anyhow::anyhow!("Agent '{}' not found", agent_name));
        }
    };

    // Initialize agent
    agent.initialize().await?;

    // Prepare input data
    let mut input_data = HashMap::new();
    input_data.insert("test_input".to_string(), serde_json::json!("Hello from CLI"));

    // Execute agent
    let result = agent.run(Some(input_data)).await?;

    // Record execution trail
    let mut trail_data = HashMap::new();
    trail_data.insert("agent_name".to_string(), serde_json::json!(agent_name));
    let output_data = result.as_ref()
        .map(|r| serde_json::json!(r))
        .unwrap_or_else(|| serde_json::json!(null));

    let trail = core::ExecutionTrail::new(agent_name.to_string(), trail_data)
        .complete_success(output_data);
    trail_recorder.record_execution(trail).await?;

    Ok(result)
}

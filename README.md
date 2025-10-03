# AgentForge Rust

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Rust](https://github.com/yourusername/agentforge-rust/actions/workflows/rust.yml/badge.svg)](https://github.com/yourusername/agentforge-rust/actions)
[![Crates.io](https://img.shields.io/crates/v/agentforge-rust)](https://crates.io/crates/agentforge-rust)
[![Documentation](https://docs.rs/agentforge-rust/badge.svg)](https://docs.rs/agentforge-rust)

A high-performance, extensible framework for building and managing AI agents in Rust. AgentForge provides the building blocks for creating autonomous agents that can process natural language, maintain conversation state, and execute complex workflows.

## Features

- 🚀 **High-performance** agent execution with async/await support
- 🧠 **Stateful conversations** with memory management
- 🔄 **Agent chaining** for complex workflows
- 🛠️ **Extensible architecture** with trait-based design
- 📊 **Execution tracing** for debugging and analysis
- 🔄 **State management** with configurable transitions
- 📝 **Template-based** prompt management
- 🔌 **Model-agnostic** design with support for multiple LLM providers

## Getting Started

### Prerequisites

- Rust 1.70 or later
- Cargo (Rust's package manager)

### Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
agentforge-rust = "0.1.0"
```

Or install from source:

```bash
git clone https://github.com/yourusername/agentforge-rust.git
cd agentforge-rust
cargo build --release
```

## Core Concepts

### Agents

Agents are the core building blocks that process inputs and produce outputs. Each agent can be configured with specific behaviors, prompts, and model settings.

### Memory

- **Conversation Memory**: Tracks conversation history and context
- **Execution Trails**: Records agent execution history for analysis
- **State Management**: Handles agent state transitions

### Components

- **AgentRegistry**: Manages available agents
- **MemoryManager**: Handles conversation state
- **TransitionResolver**: Manages state transitions
- **ParsingProcessor**: Processes model outputs

## Usage Example

```rust
use agentforge_rust::{Agent, AgentRegistry, BaseAgent, AgentConfig};
use std::collections::HashMap;

#[tokio::main]
async fn main() {
    // Initialize a new agent
    let config = AgentConfig::default();
    let mut agent = BaseAgent::new("example_agent".to_string(), config);
    
    // Register the agent
    let mut registry = AgentRegistry::new();
    registry.register_agent(Box::new(agent));
    
    // Execute the agent with input
    let mut input = HashMap::new();
    input.insert("query".to_string(), "Hello, world!".to_string());
    
    if let Some(agent) = registry.get_agent_mut("example_agent") {
        let result = agent.execute(input).await;
        println!("Agent output: {:?}", result);
    }
}
```

## Configuration

AgentForge uses YAML configuration files for agent settings. Example configuration:

```yaml
name: example_agent
description: An example agent
model:
  provider: openai
  model: gpt-4
temperature: 0.7
max_tokens: 1000
```

## Documentation

For detailed documentation, please refer to the [API Documentation](https://docs.rs/agentforge-rs).

## Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) for details on how to submit pull requests and report issues.

## License

This project is licensed under the GPL-3.0 License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Inspired by various AI agent frameworks
- Built with ❤️ using Rust

---

<p align="center">
  <a href="https://github.com/yourusername/agentforge-rust">GitHub</a> | 
  <a href="https://crates.io/crates/agentforge-rust">Crates.io</a> | 
  <a href="https://docs.rs/agentforge-rust">Documentation</a>
</p>

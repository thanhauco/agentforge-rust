# AgentForge Rust

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Rust](https://github.com/thanhauco/agentforge-rust/actions/workflows/rust.yml/badge.svg)](https://github.com/thanhauco/agentforge-rust/actions)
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
- 📝 **Template-based** prompt management with variable substitution
- 🔌 **Multiple LLM providers**: OpenAI, Anthropic, and Ollama (local models)
- 🔑 **Secure API key management** via environment variables
- 🔁 **Automatic retry logic** with exponential backoff
- 🖼️ **Multi-modal support** for vision-capable models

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
git clone https://github.com/thanhauco/agentforge-rust.git
cd agentforge-rust
cargo build --release
```

### Environment Setup

Set up your API keys as environment variables:

```bash
# For OpenAI
export OPENAI_API_KEY="your-openai-api-key"

# For Anthropic
export ANTHROPIC_API_KEY="your-anthropic-api-key"

# Ollama runs locally and doesn't require an API key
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
- **ModelFactory**: Creates appropriate model providers based on configuration

### Supported LLM Providers

#### OpenAI

- GPT-4, GPT-4 Turbo
- GPT-3.5 Turbo
- Vision models (GPT-4 Vision)

#### Anthropic

- Claude 3 (Opus, Sonnet, Haiku)
- Claude 2.1, Claude 2.0
- Multi-modal support for Claude 3

#### Ollama

- Any locally-hosted model (Llama 2, Mistral, etc.)
- Vision models (LLaVA)
- No API key required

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

AgentForge uses YAML configuration files for agent settings. Create a `.agentforge/` directory in your project root.

### Example Agent Configuration

```yaml
name: example_agent
settings:
  system:
    debug:
      mode: false
      simulated_response: null
    persona:
      enabled: false
    misc:
      on_the_fly: false
model:
  name: gpt-4
  provider: openai
  params:
    temperature: 0.7
    max_tokens: 1000
prompts:
  main: "You are a helpful assistant. User query: {query}"
params:
  temperature: 0.7
  max_tokens: 1000
parse_response_as: json
```

### Supported Providers

**OpenAI:**

```yaml
model:
  name: gpt-4
  provider: openai
  params:
    temperature: 0.7
    max_tokens: 2000
```

**Anthropic:**

```yaml
model:
  name: claude-3-sonnet-20240229
  provider: anthropic
  params:
    temperature: 1.0
    max_tokens: 4096
```

**Ollama (Local):**

```yaml
model:
  name: llama2
  provider: ollama
  params:
    temperature: 0.8
    endpoint: http://localhost:11434/api/generate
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

**Links:**
[GitHub](https://github.com/thanhauco/agentforge-rust) |
[Crates.io](https://crates.io/crates/agentforge-rust) |
[Documentation](https://docs.rs/agentforge-rust)

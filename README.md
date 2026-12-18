# Multimodal Agents

Experimental repository exploring multimodal autonomous AI agents built with **CrewAI** and local vision-capable LLMs via **Ollama**.

## Included Agent

### Product Quality Check Agent (`product_quality_check_agent.py`)
A multimodal visual inspection agent powered by `ollama/gemma3n:latest` that analyzes product images and generates structured quality assessment reports.

- **Role:** Product Quality Inspector (multimodal vision agent)
- **Framework:** CrewAI (`Agent`, `Task`, `Crew`, `Process.sequential`)
- **Model Backend:** Local Ollama (`http://localhost:11434`, `ollama/gemma3n:latest`)

## Setup & Usage

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start Ollama and pull the vision model:**
   ```bash
   ollama pull gemma3n:latest
   ollama serve
   ```

3. **Run the inspection agent:**
   ```bash
   python product_quality_check_agent.py
   ```

To inspect a different image, update the `image` URL or path in `inputs` inside `product_quality_check_agent.py`.

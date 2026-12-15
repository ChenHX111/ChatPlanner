# ChatPlanner

A Large Language Model Framework for Personalized Public Transit Routing

## Overview

ChatPlanner is a novel framework that leverages Large Language Models (LLMs) to enable preference-aware public transit routing. The framework integrates fine-tuned LLMs with Retrieval-Augmented Generation (RAG) to extract routing parameters and interpret user preferences from natural language queries, subsequently incorporating these preferences into public transit routing algorithms.

## Key Features

- **Natural Language Understanding**: Extracts routing information (origin, destination, arrival time) from free-text user queries
- **Preference Interpretation**: Interprets nuanced user preferences across multiple dimensions (accessibility, crowding, safety, sightseeing)
- **LangGraph Architecture**: Implements a directed graph workflow with seven nodes for systematic query processing
- **Fine-tuned LLM**: Domain-specific fine-tuning with specially designed input-output structure for accurate information extraction
- **RAG Component**: Retrieves contextual examples to maintain consistent preference scoring aligned with designed standards

## Repository Structure



## Methodology


## Dataset Design


## Installation



## Requirements



## Usage

### Fine-tuning



### RAG Setup



### Running ChatPlanner



## Experiments

This repository includes test data for Experiment 2, which evaluates:
- Parsing accuracy for origin, destination, and requested arrival time
- Preference interpretation accuracy
- Comparison between fine-tuning only, RAG only, and their combination

Key findings:
- Fine-tuning is essential for accurate parsing of routing information
- The combination of fine-tuning and RAG achieves superior preference interpretation compared to either component alone
- RAG provides query-specific examples that maintain consistent scoring aligned with designed standards

## Citation

If you use this code in your research, please cite:



## Authors

- **Tingting Yang**\* - Queen Mary University of London (t.yang@qmul.ac.uk)
- **Chenhao Xue**\* - University of Oxford (chenhao.xue@eng.ox.ac.uk)
- **Jun Chen** (Corresponding Author) - Queen Mary University of London (jun.chen@qmul.ac.uk)

\*These authors contributed equally to this work.

## License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

## Acknowledgments


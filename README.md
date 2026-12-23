# 🍽️ Table & Thyme — AI-Powered Restaurant Ordering Agent

An AI-powered restaurant ordering system built with **LangGraph, FastAPI, and React**. Table & Thyme uses an AI agent to understand customer orders, manage order confirmation, check inventory, and coordinate the food preparation and serving workflow.

## ✨ Overview

Table & Thyme demonstrates how an AI agent can manage a restaurant ordering workflow through structured decision-making and state management.

Instead of relying on a simple chatbot response, the application uses a **LangGraph-based workflow** to process orders, handle failures, manage partial orders, and maintain conversation state.

## 🚀 Features

- **Natural Language Order Understanding:** Understands customer requests using an LLM.
- **Structured Order Extraction:** Extracts order information into structured data.
- **Inventory Validation:** Checks whether the requested quantity is available.
- **Order Confirmation:** Supports order confirmation and partial-order handling.
- **Food Preparation Workflow:** Manages cooking and serving stages.
- **Retry Handling:** Handles order and cooking failures through workflow decisions.
- **Conversation Management:** Maintains conversation context using conversation IDs.
- **REST API:** Exposes backend functionality through FastAPI.
- **Interactive Frontend:** React-based interface for customer interaction.
- **Automated Testing:** Includes tests for API endpoints and order workflows.

## 🧠 How It Works

The application follows a state-driven workflow orchestrated using LangGraph.

```text
Customer Message
       |
       ▼
Order Understanding
       |
       ▼
Order Confirmation
       |
       ▼
Inventory Validation
       |
       ▼
Order Reservation
       |
       ▼
Food Preparation
       |
       ▼
Serving
       |
       ▼
Final Response
```

The workflow also supports conditional routing for situations such as:
- Invalid or incomplete orders
- Insufficient inventory
- Partial order confirmation
- Cooking failures and retries
- New order requests

## 🏗️ Architecture

The project is organized into three main parts:

| Component | Responsibility |
|---|---|
| LangGraph | Agent workflow, state management, and conditional routing |
| FastAPI | Backend API and conversation handling |
| React | Customer-facing user interface |

## 🛠️ Tech Stack

**AI & Agent Development**
- Python
- LangChain
- LangGraph
- Groq LLM

**Backend**
- FastAPI
- Pydantic
- Uvicorn

**Frontend**
- React
- Vite
- JavaScript
- CSS

**Testing & Tools**
- Pytest
- Git
- GitHub

## 📁 Project Structure

```text
Table-and-Thyme/
│
├── backend/
│   ├── __init__.py
│   └── api.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── tests/
│   ├── test_api.py
│   └── test_order_flow.py
│
├── main.py
├── requirements.txt
├── requirements-backend.txt
├── requirements-dev.txt
└── .gitignore
```

## ⚙️ Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/RUSHILPATEL33/Table-and-Thyme.git
cd Table-and-Thyme
```

### 2. Set up the Python environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install backend dependencies

```bash
pip install -r requirements-backend.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add your Groq API key using the environment variable name configured in the backend.

Never commit your `.env` file or expose API keys publicly.

### 5. Start the FastAPI backend

```bash
uvicorn backend.api:app --reload
```

Backend:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 6. Start the React frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite in your browser.

## 🧪 Running Tests

From the project root:

```bash
pip install -r requirements-dev.txt
pytest -v
```

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks backend health |
| GET | `/menu` | Retrieves the restaurant menu |
| POST | `/chat` | Processes customer messages and manages the ordering conversation |

## 🎯 Project Objective

The goal of Table & Thyme is to explore practical AI agent development by combining LLM-based natural language understanding with graph-based workflow orchestration.

It demonstrates how an AI application can move beyond simple question-answering and perform structured, stateful tasks.

## 👨‍💻 Author

**Rushil Patel**

B.Tech Computer Science & Engineering (Artificial Intelligence)

- GitHub: [@RUSHILPATEL33](https://github.com/RUSHILPATEL33)

---

*Built to explore the practical side of AI Engineering, Agentic AI, and workflow orchestration.*

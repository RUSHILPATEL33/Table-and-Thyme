# Table & Thyme

Minimal React frontend for the Restaurant AI Agent.

## Run locally

From the project root, install the Python dependencies and start the API:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --reload
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL printed in the terminal (normally `http://localhost:5173`).
The backend reads `GROQ_API_KEY` from the project-root `.env` file.

Set `VITE_API_BASE_URL` in a frontend `.env.local` file if the API is not at
`http://127.0.0.1:8000`.

# Start the Low-Light Detection Studio UI at http://localhost:8501
Set-Location $PSScriptRoot
& "$PSScriptRoot\.venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --browser.gatherUsageStats false

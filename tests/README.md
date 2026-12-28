From the repository root, prepare the core environment and run the suite:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_core.ps1
.\.venv\Scripts\python.exe -m pip install -r tests\requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

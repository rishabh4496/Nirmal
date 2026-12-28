C:\Users\rishr\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e nirmal-core -r tests\requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q

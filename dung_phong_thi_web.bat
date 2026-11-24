@echo off
rem Dung phong thi web cho demo: khoi tao voi mo hinh HGB_B da khoa, dung kho de dien tap (web) tu test cuoi,
rem doi chieu train (neu co), niem phong, roi thu nhanh tren ban nhap. Chay MOT lan.
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
set PY=python
if exist "%~dp0venv\Scripts\python.exe" set PY="%~dp0venv\Scripts\python.exe"
if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Scripts\python.exe" set PY="%VIRTUAL_ENV%\Scripts\python.exe"
%PY% -c "import sys; print('Python dang dung:', sys.executable)"
echo === 1/5 Khoi tao phong voi mo hinh HGB_B da khoa ===
%PY% quan_tri_phong_thi.py khoi-tao --mo-hinh HGB_B=D:\doan\tach_file\model_HGB_B.joblib --sha256 HGB_B=308e1bff5443d10c690ad1146c4cc0a8940e5db3021c53caf7aa82345908c837
if errorlevel 1 goto loi
echo === 2/5 Dung kho de dien tap (web) tu test cuoi (40 de x 4 lop x 1000 dong) ===
%PY% quan_tri_phong_thi.py tao-kho --tu D:\doan\test_moi\test_theo_file.parquet --so-de 40 --dong-moi-lop 1000 --lop Benign,DDoS,DoS,Mirai
if errorlevel 1 goto loi
echo === 3/5 Doi chieu train (bo qua neu khong co train.parquet) ===
if exist D:\doan\tach_file\train.parquet (
  %PY% quan_tri_phong_thi.py doi-chieu-train --tu D:\doan\tach_file\train.parquet
  if errorlevel 1 goto loi
) else (
  echo Khong thay D:\doan\tach_file\train.parquet: bo qua buoc nay.
)
echo === 4/5 Niem phong ===
%PY% quan_tri_phong_thi.py niem-phong
if errorlevel 1 goto loi
echo === 5/5 Thu nhanh tren ban nhap ===
%PY% quan_tri_phong_thi.py thu-nhanh
if errorlevel 1 goto loi
echo.
echo XONG. Chup man hinh cua so nay gui em (nho co dong MA NIEM PHONG).
pause
exit /b 0
:loi
echo.
echo CO LOI. Chup man hinh cua so nay gui em.
pause
exit /b 1

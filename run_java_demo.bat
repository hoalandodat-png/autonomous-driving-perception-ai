@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "lib" mkdir "lib"
if not exist "lib\onnxruntime-1.20.0.jar" (
    echo Dang tai thu vien Microsoft ONNX Runtime cho Java...
    curl.exe -sL --retry 3 "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.20.0/onnxruntime-1.20.0.jar" -o "lib\onnxruntime-1.20.0.jar"
)
if not exist "out_java" mkdir "out_java"
echo Dang bien dich ung dung Java ONNX Runtime...
javac --release 21 -encoding UTF-8 -cp "lib\*" -d "out_java" java_src\m35\*.java
if errorlevel 1 (
    echo Loi bien dich Java!
    pause
    exit /b 1
)
echo Dang mo giao dien Desktop Java ONNX (So sanh M0 Baseline 640px vs Champion Full-HD 1280px)...
java -Dfile.encoding=UTF-8 -Dsun.stdout.encoding=UTF-8 -Dsun.stderr.encoding=UTF-8 --enable-native-access=ALL-UNNAMED -cp "out_java;lib\*" m35.M35TrafficVisionApp

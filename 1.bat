@echo off
REM Windows 脚本：一键上传本地文件夹到 GitHub

REM ==== 配置区域 ====
set REPO_URL=https://github.com/faiminlaw/HSPI.git
set BRANCH=main
set COMMIT_MSG=update

echo.
echo ==== GitHub 上传脚本开始 ====
echo 当前目录：%cd%
echo.

REM 初始化仓库（如果还没初始化）
if not exist ".git" (
    echo 初始化 Git 仓库...
    git init
    git branch -M %BRANCH%
    git remote add origin %REPO_URL%
) else (
    echo 已检测到 .git 文件夹，跳过初始化...
)

REM 添加所有文件
echo 添加文件中...
git add .

REM 提交更改
echo 提交更改...
git commit -m "%COMMIT_MSG%"

REM 推送到远程仓库
echo 推送到 GitHub...
git push -u origin %BRANCH%

echo.
echo ==== 上传完成 ====
pause

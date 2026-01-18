@echo off
echo Setting up Git repository...

REM Configure Git
git config user.name "ShobhitChaturvedi"
git config user.email "shobhit@example.com"

REM Note: You need to authenticate via Git Credential Manager
REM The token should NOT be stored in this file for security reasons

REM Add or update remote (without token in URL for security)
git remote remove origin 2>nul
git remote add origin https://github.com/ShobhitChaturvedi/Textblock.git

echo.
echo Staging files...
git add .

echo.
echo Committing changes...
git commit -m "Initial commit: Semantic PDF labeling system with hybrid AI classification"

echo.
echo Renaming branch to main...
git branch -M main

echo.
echo Pushing to GitHub...
echo You may be prompted to authenticate via Git Credential Manager
git push -u origin main --force

echo.
echo Done! Check https://github.com/ShobhitChaturvedi/Textblock
pause

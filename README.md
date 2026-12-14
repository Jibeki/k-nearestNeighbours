#kNN Job recommendation project
pip freeze > requirements.txt

!!!****warning***
Yes. Move all the code that sits outside functions into main.py, not only those three lines. That includes the two read_csv lines at the top. Otherwise every import from this file reloads 4 million rows and prints all the summaries again.
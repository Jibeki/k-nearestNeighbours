python3 -m venv .venv: -m venv runs Python's built-in venv tool, which creates a folder named .venv inside gitrepo. The dot makes it a hidden folder.
source .venv/bin/activate: switches your terminal to use that private Python. Your prompt then starts with (.venv), and python and pip point into .venv. It only lasts for that terminal window. deactivate switches back.
pip install ...: pip is Python's package installer. It downloads the five libraries into .venv. This fixes your "No module named pandas" error.
pip freeze > requirements.txt: pip freeze lists every installed package with its exact version, and > writes that list to a file. Your examiners can then rebuild the same setup with pip install -r requirements.txt, which is the step that goes in your README.

***source .venv/bin/activate*****
python3 ---


Event file (long): one row = one swipe:
eventId  userId  jobName   liked
e0       u0      Nurse     1
e1       u1      Baker     0
e2       u0      Pilot     0
e3       u2      Nurse     1
e4       u1      Nurse     1

User file (wide): one row = one user, one column = one job:
userId   Nurse   Baker   Pilot
u0       1       NaN     0
u1       1       0       NaN
u2       1       NaN     NaN


***PANDAS***
    __Data structure__:
        - Series: is one-dimensional array;any data type; 
            mutable; size is not mutable;
            * two parts:
                - data part: actual array of data;
                - associated index with data;
                - data + its index;
            * creating a Series: s = pd.Series(arr);
                - index mutable;
            * create a Series from dictionary

        - Dataframe: 
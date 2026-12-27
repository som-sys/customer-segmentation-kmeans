# Customer segmentation

A weekly shopper and someone who places one big order can spend the same amount in a year. I wanted to see what changes when I factor in how recently and how often they shop.

Try [customers.csv](customers.csv) in the app. Leave out the customer ID, select the other three columns and start with three groups. The [comparison](results.png) shows the differences in buying habits across 180 synthetic customers.

## Run locally

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

[More about the data, methods and limitations](GUIDE.md)

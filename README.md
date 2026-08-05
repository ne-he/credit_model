# Credit Score Classifier

Classifies a customer's credit score as Poor, Standard, or Good from their financial
profile, and serves it through a small Streamlit form aimed at a loan officer rather than a
data scientist.

## What it takes as input

Sixteen numeric fields covering income, debt, and payment behaviour:

`Annual_Income`, `Monthly_Inhand_Salary`, `Monthly_Balance`, `Outstanding_Debt`,
`Total_EMI_per_month`, `Amount_invested_monthly`, `Credit_Utilization_Ratio`,
`Credit_History_Months`, `Interest_Rate`, `Num_Bank_Accounts`, `Num_Credit_Card`,
`Num_of_Loan`, `Num_Credit_Inquiries`, `Num_of_Delayed_Payment`, `Delay_from_due_date`,
`Changed_Credit_Limit`

Three categorical fields: `Credit_Mix`, `Payment_of_Min_Amount`, `Payment_Behaviour`.

Plus binary flags for each loan type the customer holds.

## Output

The predicted class, and the probability distribution across all three classes as a bar
chart. The distribution matters more than the label here: a Standard prediction at 40
percent confidence is a very different case from one at 95 percent, and the officer needs to
see which they are looking at.

## Design notes

**The UI is plain on purpose.** Numeric inputs carry `min_value` so impossible values cannot
be typed, and every categorical field is a dropdown restricted to the categories the model
was actually trained on. A free text field would let someone submit a category the encoder
has never seen, which fails at predict time rather than at input time.

**The model loads once.** `@st.cache_resource` keeps the pipeline in memory across
interactions. Without it, Streamlit reloads the pickle on every widget change.

**Preprocessing is inside the pipeline.** Scaling, encoding, and the model are one
serialized object, so there is no separate transform step to keep in sync at serving time.

## Layout

```
app_streamlit.py    Streamlit interface
preprocessing.py    column groups, category maps, transform logic
artifacts/          credit_score_pipeline.pkl
requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
python -m streamlit run app_streamlit.py
```

## Version pinning, read this before deploying

`scikit-learn` and `numpy` are pinned to exact versions in `requirements.txt`, and they need
to match between the machine that trained the model and wherever it is served. A pickle
written by one scikit-learn version and loaded by another can fail outright or, worse, load
and behave differently.

The pinned versions are the ones used during training, on Python 3.14. If you deploy to
Streamlit Cloud, set the Python version under Advanced settings to match. Check what you
have locally with:

```bash
pip show scikit-learn numpy
```

## Stack

scikit-learn, XGBoost, pandas, NumPy, joblib, MLflow for experiment tracking, Streamlit for
the interface.

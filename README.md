# Customer Purchase Prediction System

A machine learning mini project that predicts whether a customer will buy, using a Decision Tree classifier.
The repository also contains a small website that presents the project and lets visitors try the trained model in the browser.

**Author:** Syed Ahad Hussain, B.E. CSE (AI & ML), Mohamed Sathak A.J. College of Engineering

## What it does
- Reads `customer_purchase_dataset.csv` (500 synthetic customers, 5 features).
- Trains a Decision Tree (`max_depth=4`) on 400 customers and tests it on 100.
- Prints accuracy, a classification report, and a prediction for a new customer.
- Saves the trained model as `customer_purchase_model.pkl`.

## Results
| Measure | Value |
|---|---|
| Test accuracy (100 customers) | 62.0% |
| Recall, buyers / non-buyers | 0.84 / 0.18 |
| Majority-class baseline | 66.6% |
| 5-fold CV: Logistic Regression / Random Forest | 70.2% / 70.4% |

The data is synthetic and the features carry only a weak signal, so the tree does not beat the baseline.
The report explains this and compares the model with other approaches.

## Run the project
```bash
pip install -r requirements.txt
python customer_purchase_prediction.py
```
Keep the script and the CSV file in the same folder.

## Website
`index.html` is a static site with no build step. Open it directly in a browser, or publish it with GitHub Pages:

1. Push this folder to a GitHub repository (the files must be at the repository root).
2. Go to **Settings > Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**, select `main` and `/ (root)`, then **Save**.
4. After a minute the site is live at `https://<your-username>.github.io/<repository-name>/`.

## Files
| Path | Purpose |
|---|---|
| `index.html`, `assets/` | The website (HTML, CSS, JavaScript, images) |
| `assets/js/model.js` | The trained tree exported from scikit-learn, used by the live predictor |
| `customer_purchase_prediction.py` | The project code |
| `customer_purchase_dataset.csv` | The synthetic dataset |
| `docs/` | Full report (PDF) and presentation slides |

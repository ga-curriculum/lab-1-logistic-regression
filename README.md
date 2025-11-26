# Lab 1: Baseline Builder - Logistic Regression

## Introduction

In this lab, you'll build your first machine learning model to classify handwritten digits from the MNIST dataset. You'll use logistic regression to establish a baseline performance, learning fundamental concepts like train-test splits, model evaluation, and the importance of starting simple before moving to more complex approaches.

---

## Learning Objectives

By the end of this lab, you'll be able to:

- Load and explore the MNIST dataset using scikit-learn
- Perform basic data preprocessing and visualization for image data
- Implement a logistic regression classifier using scikit-learn
- Evaluate model performance using appropriate metrics (accuracy, confusion matrix, classification report)
- Understand the concept of a "baseline model" and why it's important in ML workflows
- Experiment with hyperparameters to improve model performance

---

## Getting Started 

### Prerequisites

Before beginning this lab, ensure you have:
- Python 3.9 or higher installed
- Basic understanding of Python programming (variables, functions, loops)
- Familiarity with Jupyter notebooks
- A code editor or Jupyter environment (local installation or Google Colab)
- Basic understanding of NumPy arrays and pandas DataFrames

### Setup Instructions 

**Option 1: Local Setup**

1. Clone or download this lab repository to your local machine
2. Navigate to the lab directory: `cd lab1_baseline_builder`
3. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
4. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```
5. Launch Jupyter notebook:
   ```bash
   jupyter notebook lab1_logistic_regression.ipynb
   ```

**Option 2: Google Colab**

1. Upload the `lab1_logistic_regression.ipynb` file to your Google Drive
2. Open the notebook with Google Colab
3. Run the first cell to install any additional dependencies
4. The MNIST dataset will be automatically downloaded when you run the data loading cells

### Lab Structure

This lab contains the following files:
- `README.md` - This file with lab instructions and overview
- `lab1_logistic_regression.ipynb` - Main Jupyter notebook with exercises
- `requirements.txt` - Python package dependencies

---

## Exercise Overview

In this lab, you will work through a complete machine learning pipeline from data loading to model evaluation. Your main goal is to train a logistic regression classifier that can accurately identify handwritten digits (0-9) from the MNIST dataset and achieve at least 90% accuracy on the test set. Along the way, you'll gain hands-on experience with essential ML concepts and workflows that will serve as the foundation for more advanced topics in later modules.

### How to Work Through the Lab

1. **Read each section carefully** - Each section in the notebook begins with an explanation of what you'll be doing and why it matters
2. **Run code cells sequentially** - Execute cells in order from top to bottom to avoid errors
3. **Complete the exercises** - Look for `# TODO:` comments that indicate where you need to write code
4. **Experiment and explore** - After completing required tasks, try modifying parameters and observing the results
5. **Answer reflection questions** - Throughout the notebook, you'll find questions to help solidify your understanding
6. **Check your work** - Compare your results with expected outputs mentioned in the notebook
7. **Don't skip visualizations** - Take time to understand what the plots are showing you about your data and model

### Tips for Success 

- **Start simple, then iterate**: Get basic code working before trying to optimize
- **Read error messages carefully**: They often tell you exactly what's wrong
- **Use the documentation**: Familiarize yourself with scikit-learn's documentation for the functions you're using
- **Print intermediate results**: Use `print()` statements to check data shapes and values as you go
- **Ask questions**: If something doesn't make sense, make a note and ask your instructor or peers
- **Save your work frequently**: Use `Ctrl+S` (or `Cmd+S` on Mac) to save your notebook regularly
- **Baseline first, optimize later**: The goal is to establish a working baseline, not to achieve perfect accuracy

---

## Additional Resources

- [Scikit-learn Logistic Regression Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [MNIST Dataset Information](http://yann.lecun.com/exdb/mnist/)
- [Scikit-learn User Guide: Supervised Learning](https://scikit-learn.org/stable/supervised_learning.html)
- [Understanding Classification Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)
- [Matplotlib Pyplot Tutorial](https://matplotlib.org/stable/tutorials/introductory/pyplot.html)
- [Pandas Getting Started](https://pandas.pydata.org/docs/getting_started/index.html)
- [Google Colab Guide](https://colab.research.google.com/notebooks/basic_features_overview.ipynb)

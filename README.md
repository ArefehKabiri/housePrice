House Price Prediction using Linear Regression
=============================================

This project builds a Linear Regression model to predict house prices based on features such as area, number of rooms, location (address), and availability of amenities like parking, warehouse, and elevator.

Dataset
-------
The dataset used is a CSV file named 'housePrice.csv'. It must contain at least the following columns:

- Area: Size of the house (in square meters)
- Room: Number of rooms
- Parking: Whether the house has a parking spot (True/False)
- Warehouse: Whether there is a warehouse/storage room (True/False)
- Elevator: Whether the building has an elevator (True/False)
- Address: Categorical value representing the location of the property
- Price: Target variable (house price)

Steps Performed
---------------
1. **Load and clean data**
   - Remove invalid or missing values in 'Area' and 'Address'
   - Filter out unrealistic area values (< 20 or > 500)

2. **Feature Engineering**
   - Encode binary features (Parking, Warehouse, Elevator)
   - Label encode the 'Address' column

3. **Model Building**
   - Use scikit-learn's LinearRegression model
   - Split the dataset into training and testing sets
   - Train the model on the training set
   - Evaluate the model using Mean Squared Error and R² Score

4. **Results**
   - Print model performance metrics
   - Display the learned coefficients for each feature

Requirements
------------
- Python 3.x
- pandas
- scikit-learn

To install dependencies:
pip install pandas scikit-learn

How to Run
----------
1. Make sure the file `housePrice.csv` is in the specified path (or update the code with the correct path).
2. Run the Python script:
   python your_script_name.py

Author
----------
َArefeh Kabiri
------
This project was created as a basic regression modeling example using Python and scikit-learn.


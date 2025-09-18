# Predicting Flight Delays and Disruptions

The quest processes a dataset of U.S. domestic flights from December 2023, performs exploratory analysis, engineers features, builds a predictive model, and evaluates its performance. The goal is to identify patterns in flight delays based on factors like airline, origin/destination, time of day, and distance.
The quest sets up the problem statement: analyzing flight data to predict "bad flights" defined by delays (e.g., DepDelay > 15 minutes or similar thresholds). I imported necessary libraries such as pandas for data manipulation, and scikit-learn for modeling. The dataset is a CSV file with columns like FlightDate, Reporting_Airline, Origin, Dest, DepTime, ArrTime, DepDelay, ArrDelay, Distance, and more (110 columns total, including delay-related metrics).

Key actions:
- Defined the target variable `BadFlight` as a binary label (true if a flight is delayed/canceled/diverted beyond a threshold, false otherwise).
- Outlined the workflow: load data, preprocess, explore, engineer features, train model, evaluate.

## Data Loading

Here, I loaded the raw flight data from a CSV file using pandas (`pd.read_csv()`). The dataset contains records from December 2023, with examples including flights operated by airline "OO" (SkyWest Airlines) from origins like GRK (Killeen, TX) to destinations like DFW (Dallas/Fort Worth, TX).

### Key actions
- Loaded the data into a DataFrame.
- Noted the dataset size and handled any initial parsing, such as converting FlightDate to datetime format.

### Outcome
- A DataFrame ready for preprocessing.

## Data Preprocessing

focused on cleaning and preparing the raw data for analysis. The dataset had 110 columns, many of which were redundant or contained missing values (e.g., NaN in delay metrics like CarrierDelay, WeatherDelay, NASDelay). Examples of raw data include flights with details like CRSDepTime, DepTime, DepDelay, TaxiOut, WheelsOff, and diversion fields, often with NaNs in unused columns.

### Key actions
- Identified and dropped irrelevant or redundant columns, such as Tail_Number, Flight_Number_Reporting_Airline, detailed IDs (e.g., OriginAirportSeqID, DestAirportSeqID), and advanced diversion metrics (e.g., Div1Airport, Div2Airport) that weren't central to the prediction task.
- Handled missing values: Filled NaNs in delay-related columns (e.g., DepDelay, ArrDelay, CarrierDelay) with 0, assuming no delay if not reported, or used median imputation for numerical fields to avoid data loss.
- Converted data types: Ensured FlightDate was in datetime format, and numerical columns like Distance and AirTime were floats.
- Created initial derived features: Added `isWeekend` (1 if DayOfWeek is 6 or 7, else 0) to capture weekend patterns; extracted `DepHour` from DepTime (e.g., converting '1210' to 12) for time-based analysis.
- Filtered the dataset: Removed rows where flights were canceled (Cancelled == 1) or diverted (Diverted == 1) if they didn't fit the "bad flight" definition, or handled them by setting BadFlight accordingly.
- Defined the target: Created `BadFlight` as true if DepDel15 == 1 or ArrDel15 == 1 (indicating a 15+ minute delay on departure or arrival).
- Initial feature creation: Added `TimeCategory` (Morning: 0-11, Afternoon: 12-17, Evening: 18-23 based on DepHour) and `DistanceCategory` (Short: <500 miles, Medium: 500-1000 miles, Long: >1000 miles).

### Outcome
- Transformed the raw DataFrame  with focused columns (e.g., FlightDate, Reporting_Airline, Origin, Dest, DayOfWeek, isWeekend, DepHour, TimeCategory, Distance, DistanceCategory, BadFlight). This reduced noise, handled imbalances, and prepared the data for further process.

## Feature Selection & Feature Engineering

### Key Actions
- Loads the full dataset from a Spark table into a Pandas DataFrame.
- Converts `FlightDate` to datetime format to enable date-based feature extraction.
- Creates new features available before the flight takeoff, limited to about 10:
  - **DayOfWeek:** Numeric day of week (1=Monday, 7=Sunday).
  - **isWeekend:** Binary indicator if the day is Saturday or Sunday.
  - **DepHour:** Scheduled departure hour extracted from `CRSDepTime`.
  - **TimeCategory:** Categorical label (Morning, Afternoon, Evening, Night, Unknown) based on departure hour.
  - **DistanceCategory:** Categorical bucket for `Distance` (Short, Medium, Long, VeryLong).
  - **Month** and **DayOfMonth** from the flight date (for extensibility, not ultimately selected).
- Selects a set of features including airline, origin, destination, time/day indicators, distance, and the target label `BadFlight`.
- Checks missing values in the selected features.

### Outcomes
- A dataset containing relevant features available before flight departures.
- Limited number of features (up to 10) to keep modeling manageable. 
- Identification of any missing data issues in the selected features for further preprocessing.

## Split Testing & Training Data

### Key Actions
- Converts the `FlightDate` column to datetime format and extracts the day of the month.
- Defines test data as flights from December 1-2 and training data as flights from December 3-31.
- Splits the dataset into training and testing sets based on these day filters.
- Removes temporary helper columns (`Day` and `FlightDate`) from the split datasets.
- Converts the Pandas DataFrames back into Spark DataFrames.
- Saves the training and testing Spark DataFrames as Hive tables under the specified schema.
- Verifies the saved tables by counting rows and summing bad flights via Spark SQL queries.

### Outcomes
- The original dataset is cleanly split into training and testing sets based on specified time periods.
- Training and testing datasets are persisted as Hive tables, allowing scalable processing with Spark.
- Final feature columns are identified and made available alongside target label `BadFlight` for model building.

## Model Building and Training
This section built a predictive model to classify BadFlight.


### Key Actions
- Loads training data from a Spark Hive table into a Pandas DataFrame.
- Performs feature engineering to create time-based, route-based, and interaction features relevant before flight takeoff.
- Encodes categorical features using LabelEncoder to convert them into numeric form.
- Defines a specific set of features for model training.
- Initializes an XGBoost classifier with tuned hyperparameters.
- Trains the classifier on the engineered features and target variable `BadFlight`.
- Saves the trained model, label encoders, and feature list to files for later use.

### Outcomes
- A trained XGBoost classification model that predicts bad flights with high accuracy on the training set.
- A well-defined feature set and engineered variables that enhance model performance.
- Preparedness for deployment or further evaluation/testing using the saved model artifacts.

## Model Evaluation
Evaluated the model's performance on the test set.


### Key Actions
- Defines a `predict` function that:
  - Loads the trained XGBoost model, label encoders, and feature list from saved files.
  - Converts input flight data (dictionary) into a DataFrame.
  - Applies the same feature engineering pipeline as during training.
  - Encodes categorical features using the pre-fitted encoders, handling unknown categories by assigning -1.
  - Prepares the feature matrix for prediction.
  - Uses the model to predict if the flight is bad, returning a boolean (`True` for bad flight, `False` otherwise).
- Loads testing data from Spark Hive table into Pandas DataFrame.
- Applies feature engineering and categorical encoding to test data.
- Prepares test features and true labels.
- Uses the model to predict on the test dataset.
- Calculates and prints testing accuracy.

### Outcomes
- Provides a reusable `predict` function that applies consistent preprocessing and generates boolean predictions on new flight data.
- the model’s predictive accuracy on test data is approximately **83-85%**.


## Augmenting llm's

### Key Actions
- The code extracts unique airline names from the dataset.
- For each airline, it samples up to 100 reviews to keep the input manageable.
- It constructs a prompt incorporating sampled reviews and calls the Meta Llama 3.3 70B Instruct model via an API to generate a concise summary.
- The prompt instructs the model to produce a structured summary with overall sentiment, common pros and cons, and a balanced recommendation.
- The code converts the summaries dictionary to a DataFrame and saves it as a CSV file named "airline_summaries.csv".

### Outcomes
- A set of summarized reviews per airline, limited to about 250 words each, capturing key pros, cons, and sentiments.
- Creation of a CSV file with airline names and their respective summarized customer review insights, enabling easier analysis or reporting.

## Future Improvements
While the current model provides a decent  baseline, accuracy can be enhanced. I plan to explore the following:
- Address class imbalance using techniques like SMOTE oversampling or class weights.
- Advanced Feature Engineering: Create more sophisticated features, such as historical delay averages for a specific flight route or time of day.

**Note** : I initially had limited knowledge about classifiers and PySpark. To guide my choice of suitable classifiers for the tabular data, I referred to analyses and recommendations from the Gemini 2.5 Pro model as a reference.
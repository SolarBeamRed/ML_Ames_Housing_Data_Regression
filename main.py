from pathlib import Path
from src.data.load_data import load_data
from src.utils.config import DATA_PATH
from src.models.save_load import save_model, load_model
from src.models.evaluate import evaluate_model
from src.models.predict_user import predict_from_csv

def print_menu():
    print('='*100)
    print('AMES HOUSING PRICE PREDICTION'.center(100))
    print('='*100)
    print('Please enter a choice! ')
    print('1. Build & Train Model')
    print('2. Evaluate Saved Model')
    print('3. Predict from CSV')
    print('4. Exit')
    print('-' * 100)

def get_choice():
    try:
        return int(input('Enter choice: '))
    except ValueError:
        return None

def main():
    X_train, X_test, y_train, y_test = load_data(DATA_PATH)
    while True:
        print_menu()
        ch = get_choice()

        if ch is None:
            print('Input not valid. Please enter a number!')

        elif ch == 1:
            print('[TRAIN MODEL]'.center(50))
            print('Training model...')
            save_model(X_train, y_train)
            print('Model built and trained successfully!\n')

        elif ch == 2:
            print('[EVALUATE MODEL]'.center(50))
            print('Evaluating model on test data...')
            model = load_model()
            rmse, r2 = evaluate_model(model, X_test, y_test)
            print('RMSE on test data:', rmse)
            print(f'R2 score on test data: {r2} \n')

        elif ch == 3:
            print('[PREDICTION]'.center(50))
            print("Only csv files can be given as input currently, sorry if that's an inconvenience!")
            file_path = Path(input('Enter path of CSV file: '))
            if not file_path.exists():
                print("Path doesn't exist! Please verify and try again\n")
            elif not file_path.is_file():
                print("Given path is not a file! Please check again\n")
            elif file_path.suffix != '.csv':
                print('Sorry, only CSV files are currently supported\n')
            else:
                model = load_model()
                predictions = predict_from_csv(model, file_path)
                for i, prediction in enumerate(predictions):
                    print(f'Row {i+1}: {prediction:.2f}')

        elif ch == 4:
            print('Exiting, thanks for using!')
            break

        else:
            print('Input not valid, please try again!')

if __name__ == '__main__':
    main()
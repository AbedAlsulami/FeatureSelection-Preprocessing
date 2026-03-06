if __name__ == "__main__":

    # heart_disease_Modelling_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('heart_disease.csv')
    X_raw = data.drop('target', axis=1)
    y_raw = data['target']


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # Example: bin 'age' into categories
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                encoder = LabelEncoder()
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def compute_specificity(y_true, y_pred):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for outer_train_idx, outer_test_idx in outer_cv.split(X_raw, y_raw):

            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)

            # (Optional) print inner accuracies per outer fold
            print(f"Repeat {r}, Outer fold mean inner accuracy: {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, 1]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob)
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}, Mean Inner Accuracy over all folds: {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc)
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'heart_disease_Modelling_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')  # Limit sheet name length
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # Bank_Personal_Loan_Modelling_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('Bank_Personal_Loan_Modelling.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['Personal Loan'].astype(int)

    print("Target labels:", y_raw.unique())


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # Example – if you have an 'age' column and want to bin it:
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                encoder = LabelEncoder()
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def shift_non_negative(X):
        """Shift all features so they are non-negative (required by MultinomialNB)."""
        X = X.copy()
        shift_val = X.min().min()
        if shift_val < 0:
            X = X - shift_val
        return X


    def compute_specificity(y_true, y_pred):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ set to 1000 for your full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")
        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                # shift to non-negative
                X_inner_train = shift_non_negative(X_inner_train)
                X_inner_val = shift_non_negative(X_inner_val)

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            X_outer_train_prep = shift_non_negative(X_outer_train_prep)
            X_outer_test_prep = shift_non_negative(X_outer_test_prep)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)
            # get prob of class "1"
            class1_index = list(model.classes_).index(1)
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class1_index]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label=1))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label=1))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label=1)
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'Bank_Personal_Loan_Modelling_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')  # Limit sheet name length
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # Breast_Cancer_Modelling_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('Breast_Cancer.csv')
    X_raw = data.drop('Status', axis=1)
    y_raw = data['Status']

    print("Target labels:", y_raw.unique())


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # Example: bin 'age' if present
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                encoder = LabelEncoder()
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def compute_specificity(y_true, y_pred):
        # 'Alive' is the positive class, so 'Dead' is the negative class
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=['Dead', 'Alive']).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")
        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)
            class_alive_index = list(model.classes_).index('Alive')
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class_alive_index]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label='Alive'))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label='Alive'))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label='Alive')
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'Breast_Cancer_Modelling_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')  # Excel sheet names max ~31 chars
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # survey lung cancer_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('survey lung cancer.csv')
    X_raw = data.drop('LUNG_CANCER', axis=1)
    y_raw = data['LUNG_CANCER']

    print("Target labels:", y_raw.unique())


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # Example: if you have 'age' and want to bin it
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def compute_specificity(y_true, y_pred):
        # Assume 'YES' = positive class, so 'NO' is negative
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=['NO', 'YES']).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100 # ✅ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)
            class_yes_index = list(model.classes_).index('YES')
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class_yes_index]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label='YES'))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label='YES'))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label='YES')
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'survey lung cancer_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')  # Excel sheet names max ~31 chars
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # online_shoppers_intention_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('online_shoppers_intention.csv')

    X_raw = data.drop('Revenue', axis=1)

    # ✅ Force Revenue labels to consistent uppercase strings: 'TRUE'/'FALSE'
    y_raw = data['Revenue'].astype(str).str.upper()
    print("Unique target labels:", y_raw.unique())  # Sanity check


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # If you had 'age', you could bin here (kept for consistency)
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def compute_specificity(y_true, y_pred):
        # ✅ Ensure TRUE is positive, FALSE is negative
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=['FALSE', 'TRUE']).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ set to 1000 for your final experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)

            # ✅ Safe index for 'TRUE' class probability
            class_true_idx = list(model.classes_).index('TRUE')
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class_true_idx]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label='TRUE'))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label='TRUE'))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label='TRUE')
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'online_shoppers_intention_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')  # Excel sheet names max ~31 chars
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # online_shoppers_intention_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('online_shoppers_intention.csv')

    X_raw = data.drop('Revenue', axis=1)

    # ✅ Force Revenue labels to consistent uppercase strings: 'TRUE'/'FALSE'
    y_raw = data['Revenue'].astype(str).str.upper()
    print("Unique target labels:", y_raw.unique())  # Sanity check


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # If you had 'age', you could bin here (kept for consistency)
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def compute_specificity(y_true, y_pred):
        # ✅ Ensure TRUE is positive, FALSE is negative
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=['FALSE', 'TRUE']).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 1  # ✅ set to 1000 for your final experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)

            # ✅ Safe index for 'TRUE' class probability
            class_true_idx = list(model.classes_).index('TRUE')
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class_true_idx]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label='TRUE'))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label='TRUE'))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label='TRUE')
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'online_shoppers_intention_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')  # Excel sheet names max ~31 chars
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # WA_Fn-UseC_-Telco-Customer-Churn_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

    X_raw = data.drop('Churn', axis=1)

    # ✅ Force consistent 'Yes'/'No' casing
    y_raw = data['Churn'].astype(str).str.capitalize()
    print("Target labels:", y_raw.unique())


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # Placeholder if you later want to bin numeric features like age
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def compute_specificity(y_true, y_pred):
        # 'Yes' = positive, 'No' = negative
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=['No', 'Yes']).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)
            class_yes_idx = list(model.classes_).index('Yes')
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class_yes_idx]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label='Yes'))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label='Yes'))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label='Yes')
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'Telco_Customer_Churn_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # UCI_Credit_Card_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('UCI_Credit_Card.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['default.payment.next.month'].astype(int)

    print("Target labels:", y_raw.unique())


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # Example: bin 'age' if present
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def shift_non_negative(X):
        """Shift features so all values are non-negative (needed for MultinomialNB)."""
        X = X.copy()
        min_val = X.min().min()
        if min_val < 0:
            X = X - min_val
        return X


    def compute_specificity(y_true, y_pred):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ set to 1000 for your full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                # Shift to non-negative for MultinomialNB
                X_inner_train = shift_non_negative(X_inner_train)
                X_inner_val = shift_non_negative(X_inner_val)

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            X_outer_train_prep = shift_non_negative(X_outer_train_prep)
            X_outer_test_prep = shift_non_negative(X_outer_test_prep)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)
            class1_idx = list(model.classes_).index(1)
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class1_idx]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label=1))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label=1))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label=1)
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'UCI_Credit_Card_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # risk_factors_cervical_cancer_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('risk_factors_cervical_cancer.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['Biopsy'].astype(int)

    print("Target labels:", y_raw.unique())


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def shift_non_negative(X):
        """Shift all features to be non-negative (required for MultinomialNB)."""
        X = X.copy()
        min_val = X.min().min()
        if min_val < 0:
            X = X - min_val
        return X


    def compute_specificity(y_true, y_pred):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ set to 1000 for your full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                # Shift to non-negative
                X_inner_train = shift_non_negative(X_inner_train)
                X_inner_val = shift_non_negative(X_inner_val)

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            X_outer_train_prep = shift_non_negative(X_outer_train_prep)
            X_outer_test_prep = shift_non_negative(X_outer_test_prep)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)
            class1_idx = list(model.classes_).index(1)
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class1_idx]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label=1))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label=1))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label=1)
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'risk_factors_cervical_cancer_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # spambase_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('spambase.csv')

    X_raw = data.drop('spam', axis=1)
    # ✅ Keep as integer 0/1
    y_raw = data['spam'].astype(int)
    print("Target labels:", y_raw.unique())


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # Included for consistency with other scripts; likely unused for spambase
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def compute_specificity(y_true, y_pred):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ Increase to 1000 for final run
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)
            class1_idx = list(model.classes_).index(1)
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class1_idx]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label=1))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label=1))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label=1)
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'spambase_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')  # Excel sheet names max ~31 chars
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # DIA_trainingset_RDKit_descriptors_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('DIA_trainingset_RDKit_descriptors.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['Label'].astype(int)

    print("Target labels:", y_raw.unique())


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # Kept for consistency; likely unused here
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def shift_non_negative(X):
        """Shift all features so they are non-negative (needed for MultinomialNB)."""
        X = X.copy()
        min_val = X.min().min()
        if min_val < 0:
            X = X - min_val
        return X


    def compute_specificity(y_true, y_pred):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ set to 1000 for your full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                # Shift to non-negative
                X_inner_train = shift_non_negative(X_inner_train)
                X_inner_val = shift_non_negative(X_inner_val)

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            X_outer_train_prep = shift_non_negative(X_outer_train_prep)
            X_outer_test_prep = shift_non_negative(X_outer_test_prep)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)
            class1_idx = list(model.classes_).index(1)
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class1_idx]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label=1))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label=1))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label=1)
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'DIA_trainingset_RDKit_descriptors_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # TUANDROMD_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from numpy import mean
    import xlsxwriter

    # -------------------------------
    # Load Data
    # -------------------------------
    data = pd.read_csv('TUANDROMD.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['Label']  # adjust to .astype(int) if your labels are 0/1 integers

    print("Target labels:", y_raw.unique())


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        # Placeholder if you ever have an 'age' column to bin
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def compute_specificity(y_true, y_pred):
        # assumes binary with "negative" label first, "positive" label second
        labels = sorted(list(set(y_true) | set(y_pred)))
        if len(labels) != 2:
            raise ValueError(f"Expected 2 classes, got {labels}")
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ set to 1000 for final run
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)

            # figure out positive label (assume the "1" or second label is positive)
            classes = list(model.classes_)
            if len(classes) != 2:
                raise ValueError(f"Expected binary classes, got {classes}")
            pos_label = classes[1]

            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, classes.index(pos_label)]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label=pos_label))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label=pos_label))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label=pos_label)
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'TUANDROMD_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

    # bank-full_Naive_Only_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from numpy import mean
    import xlsxwriter

    # --- Load Data ---
    data = pd.read_csv('bank-full.csv')
    X_raw = data.iloc[:, :-1]

    # ✅ Map target: 'yes' → 1, 'no' → 0
    y_raw = data['y'].map({'no': 0, 'yes': 1})

    print("Target labels:", y_raw.unique())


    # -------------------------------
    # Preprocessing Functions
    # -------------------------------
    def handle_missing_values(X):
        X = X.copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

        return X


    def convert_numeric_to_categorical(X):
        X = X.copy()
        if 'age' in X.columns:
            X['age_binned'] = pd.cut(
                X['age'],
                bins=[0, 40, 50, 60, 70, 100],
                labels=False
            )
            X.drop('age', axis=1, inplace=True)
        return X


    def encode_categoricals(X):
        X = X.copy()
        encoder = LabelEncoder()
        for col in X.columns:
            if X[col].dtype == object or len(X[col].unique()) < 10:
                X[col] = encoder.fit_transform(X[col].astype(str))
        return X


    def preprocess(X):
        X = handle_missing_values(X)
        X = convert_numeric_to_categorical(X)
        X = encode_categoricals(X)
        return X


    def shift_non_negative(X):
        X = X.copy()
        min_val = X.min().min()
        if min_val < 0:
            X = X - min_val
        return X


    def compute_specificity(y_true, y_pred):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # -------------------------------
    # Nested Cross-Validation (10x10)
    # -------------------------------
    repeats = 100  # ✅ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    for r in range(repeats):
        print(f"\n=== Repeat {r} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=r
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        # store mean inner accuracy for each outer fold
        all_inner_fold_acc = []

        for fold_idx, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_outer_train = X_raw.iloc[outer_train_idx].copy()
            y_outer_train = y_raw.iloc[outer_train_idx]
            X_outer_test = X_raw.iloc[outer_test_idx].copy()
            y_outer_test = y_raw.iloc[outer_test_idx]

            # -----------------------
            # Inner CV (second 10-fold)
            # -----------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=r
            )

            inner_acc = []

            for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
                X_inner_train = preprocess(X_outer_train.iloc[inner_train_idx])
                y_inner_train = y_outer_train.iloc[inner_train_idx]

                X_inner_val = preprocess(X_outer_train.iloc[inner_val_idx])
                y_inner_val = y_outer_train.iloc[inner_val_idx]

                # ✅ Shift to non-negative
                X_inner_train = shift_non_negative(X_inner_train)
                X_inner_val = shift_non_negative(X_inner_val)

                model = MultinomialNB()
                model.fit(X_inner_train, y_inner_train)
                y_inner_pred = model.predict(X_inner_val)

                acc = accuracy_score(y_inner_val, y_inner_pred)
                inner_acc.append(acc)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # -----------------------
            # Train on full outer-train and evaluate on outer-test
            # -----------------------
            X_outer_train_prep = preprocess(X_outer_train)
            X_outer_test_prep = preprocess(X_outer_test)

            X_outer_train_prep = shift_non_negative(X_outer_train_prep)
            X_outer_test_prep = shift_non_negative(X_outer_test_prep)

            model = MultinomialNB()
            model.fit(X_outer_train_prep, y_outer_train)

            y_outer_pred = model.predict(X_outer_test_prep)
            class1_idx = list(model.classes_).index(1)
            y_outer_prob = model.predict_proba(X_outer_test_prep)[:, class1_idx]

            outer_acc.append(accuracy_score(y_outer_test, y_outer_pred))
            outer_sens.append(recall_score(y_outer_test, y_outer_pred, pos_label=1))
            outer_spec.append(compute_specificity(y_outer_test, y_outer_pred))
            outer_f1.append(f1_score(y_outer_test, y_outer_pred, pos_label=1))

            fpr, tpr, _ = roc_curve(y_outer_test, y_outer_prob, pos_label=1)
            outer_auc.append(auc(fpr, tpr))

        # Overall mean inner accuracy for this repeat
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {r}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        # Store results for this repeat
        results.append({
            'Repeat': r,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    results_df = pd.DataFrame(results)
    print("\nSummary over repeats:")
    print(results_df)

    # -------------------------------
    # Save to Excel with histograms
    # -------------------------------
    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1',
        'Outer CV AUC'
    ]

    excel_file = 'bank-full_Naive_Only_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    # Create histogram sheets
    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All done! Results and histograms saved to {excel_file}')

if __name__ == "__main__":

    # breast_cancer_pipeline_double_10cv.py

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed

    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
    )
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # ----------------------------
    # Utility Functions
    # ----------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * entropy(df[df[feature] == values[i]][target], alpha)
            for i in range(len(values))
        )
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * gini(df[df[feature] == values[i]][target], beta)
            for i in range(len(values))
        )
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    # --- Preprocessing (applied inside CV) ---

    def preprocess_data(X):
        """
        Simple per-fold preprocessing:
          - mean imputation for numeric
          - most_frequent imputation + label encoding for categoricals
        (Fits independently on each call, which is OK because we call it
         separately on each training fold.)
        """
        X = pd.DataFrame(X).copy()

        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])

            encoder = LabelEncoder()
            for col in categorical_cols:
                X[col] = encoder.fit_transform(X[col])

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        df_temp = pd.concat(
            [X_train_fold.reset_index(drop=True),
             y_train_fold.reset_index(drop=True)],
            axis=1
        )
        df_temp = df_temp.rename(columns={df_temp.columns[-1]: 'target'})

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]  # Top 10 features


    # ----------------------------
    # Inner 10-fold CV (Second CV)
    # ----------------------------

    def inner_cv_score(X_train_outer, y_train_outer,
                       alpha, beta, gamma,
                       inner_splits=10, random_state=42):
        """
        Second 10-fold cross validation (inner loop).
        Returns mean accuracy across inner folds for given (alpha, beta, gamma).
        """
        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state
        )

        inner_accuracies = []

        for inner_train_idx, inner_val_idx in inner_cv.split(X_train_outer, y_train_outer):
            X_inner_train = preprocess_data(X_train_outer.iloc[inner_train_idx])
            X_inner_val = preprocess_data(X_train_outer.iloc[inner_val_idx])

            y_inner_train = y_train_outer.iloc[inner_train_idx]
            y_inner_val = y_train_outer.iloc[inner_val_idx]

            selected_features = feature_selection(
                X_inner_train, y_inner_train, alpha, beta, gamma
            )

            X_inner_train_sel = X_inner_train[selected_features]
            X_inner_val_sel = X_inner_val[selected_features]

            model = MultinomialNB()
            model.fit(X_inner_train_sel, y_inner_train)
            y_inner_pred = model.predict(X_inner_val_sel)

            acc = accuracy_score(y_inner_val, y_inner_pred)
            inner_accuracies.append(acc)

        return mean(inner_accuracies)


    # ----------------------------
    # Repeated Nested 10x10 CV
    # ----------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    # Load once (dataset → first 10-cross validation)
    data = pd.read_csv('Breast_Cancer.csv')
    df = pd.DataFrame(data)

    features = df.iloc[:, :-1]
    df['target'] = df['Status']
    y_full = df['target']
    X_full = features

    # Define positive / negative labels for sensitivity & specificity
    positive_label = 'Alive'
    negative_label = [lab for lab in np.unique(y_full) if lab != positive_label][0]

    for repeat in range(0, 9):
        print(f"\n🔁 Repeat {repeat} of 1000")

        outer_cv = StratifiedKFold(
            n_splits=10,
            shuffle=True,
            random_state=repeat
        )

        outer_metrics = []

        # ----- First 10-fold CV (outer) -----
        for outer_train_idx, outer_test_idx in outer_cv.split(X_full, y_full):
            X_train_outer = X_full.iloc[outer_train_idx]
            y_train_outer = y_full.iloc[outer_train_idx]

            X_test_outer = X_full.iloc[outer_test_idx]
            y_test_outer = y_full.iloc[outer_test_idx]

            # ----- Second 10-fold CV (inner) for parameter tuning -----
            # Inner performance evaluation: Accuracy
            inner_scores = Parallel(n_jobs=-1)(
                delayed(inner_cv_score)(
                    X_train_outer, y_train_outer,
                    a, b, g,
                    inner_splits=10,
                    random_state=repeat
                )
                for (a, b, g) in grid_params
            )

            best_idx = int(np.argmax(inner_scores))
            best_alpha, best_beta, best_gamma = grid_params[best_idx]
            best_inner_acc = inner_scores[best_idx]

            # ----- Preprocessing + Feature Selection with best params -----
            X_train_outer_prep = preprocess_data(X_train_outer)
            X_test_outer_prep = preprocess_data(X_test_outer)

            best_features = feature_selection(
                X_train_outer_prep, y_train_outer,
                best_alpha, best_beta, best_gamma
            )

            X_train_sel = X_train_outer_prep[best_features]
            X_test_sel = X_test_outer_prep[best_features]

            # ----- ML Algorithm: Naïve Bayes -----
            model = MultinomialNB()
            model.fit(X_train_sel, y_train_outer)

            y_test_pred = model.predict(X_test_sel)
            y_test_prob = model.predict_proba(X_test_sel)[:, 1]

            # ----- Outer performance evaluation -----
            accuracy = accuracy_score(y_test_outer, y_test_pred)
            sensitivity = recall_score(y_test_outer, y_test_pred,
                                       pos_label=positive_label)
            specificity = recall_score(y_test_outer, y_test_pred,
                                       pos_label=negative_label)
            f1 = f1_score(y_test_outer, y_test_pred,
                          pos_label=positive_label)

            fpr, tpr, _ = roc_curve(y_test_outer, y_test_prob,
                                    pos_label=positive_label)
            auc_val = auc(fpr, tpr)

            outer_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val,
                'best_inner_acc': best_inner_acc
            })

        # --- Aggregate outer metrics for this repeat ---
        mean_acc = mean([m['accuracy'] for m in outer_metrics])
        se_acc = sem([m['accuracy'] for m in outer_metrics])

        mean_sens = mean([m['sensitivity'] for m in outer_metrics])
        se_sens = sem([m['sensitivity'] for m in outer_metrics])

        mean_spec = mean([m['specificity'] for m in outer_metrics])
        se_spec = sem([m['specificity'] for m in outer_metrics])

        mean_f1 = mean([m['f1'] for m in outer_metrics])
        se_f1 = sem([m['f1'] for m in outer_metrics])

        mean_auc = mean([m['auc'] for m in outer_metrics])
        se_auc = sem([m['auc'] for m in outer_metrics])

        print(
            f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} | "
            f"Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} | "
            f"Specificity: {mean_spec:.4f} ± {se_spec:.4f} | "
            f"F1: {mean_f1:.4f} ± {se_f1:.4f} | "
            f"AUC: {mean_auc:.4f} ± {se_auc:.4f}"
        )

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # ----------------------------
    # Save Excel & Histograms
    # ----------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(results_df[column], bins=20,
                 edgecolor='black', orientation='horizontal')
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)  # Metric on y-axis
        plt.xlabel('Frequency')  # Frequency on x-axis
        plt.grid(True)
        plt.tight_layout()
        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter(
            'Breast_Cancer_1000Repeats_Double10CV_GridSearch_Parallel.xlsx',
            engine='xlsxwriter'
    ) as writer:
        results_df.to_excel(writer, sheet_name='Results', index=False)
        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')

        row = 0
        col = 0
        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(row + 1, col, file,
                                   {'x_scale': 0.7, 'y_scale': 0.7})
            row += 20

    print(
        "\n✅ Excel file saved with results and embedded histograms: "
        "'Breast_Cancer_1000Repeats_Double10CV_GridSearch_Parallel.xlsx'"
    )

    # heart_disease_pipeline_double_10cv_gridsearch_parallel.py

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed

    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # ----------------------------
    # Utility Functions
    # ----------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * entropy(df[df[feature] == values[i]][target], alpha)
            for i in range(len(values))
        )
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * gini(df[df[feature] == values[i]][target], beta)
            for i in range(len(values))
        )
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    def preprocess_data(X):
        """
        Preprocessing done inside CV:
          - Mean imputation for numeric
          - Most-frequent imputation + label encoding for categoricals
        """
        X = pd.DataFrame(X).copy()

        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])

            encoder = LabelEncoder()
            for col in categorical_cols:
                X[col] = encoder.fit_transform(X[col])

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        # Concatenate and rename target column explicitly
        df_temp = pd.concat(
            [X_train_fold.reset_index(drop=True),
             y_train_fold.reset_index(drop=True)],
            axis=1
        )
        df_temp = df_temp.rename(columns={df_temp.columns[-1]: 'target'})

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]  # Top 10 features


    # ----------------------------
    # Inner 10-fold CV (Second CV)
    # ----------------------------

    def inner_cv_score(X_train_outer, y_train_outer,
                       alpha, beta, gamma,
                       inner_splits=10, random_state=42):
        """
        Second 10-fold cross validation (inner loop).
        Returns mean accuracy across inner folds for (alpha, beta, gamma).
        """
        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state
        )

        inner_accuracies = []

        for inner_train_idx, inner_val_idx in inner_cv.split(X_train_outer, y_train_outer):
            X_inner_train = preprocess_data(X_train_outer.iloc[inner_train_idx])
            X_inner_val = preprocess_data(X_train_outer.iloc[inner_val_idx])

            y_inner_train = y_train_outer.iloc[inner_train_idx]
            y_inner_val = y_train_outer.iloc[inner_val_idx]

            selected_features = feature_selection(
                X_inner_train, y_inner_train, alpha, beta, gamma
            )

            X_inner_train_sel = X_inner_train[selected_features]
            X_inner_val_sel = X_inner_val[selected_features]

            model = MultinomialNB()
            model.fit(X_inner_train_sel, y_inner_train)
            y_inner_pred = model.predict(X_inner_val_sel)

            acc = accuracy_score(y_inner_val, y_inner_pred)
            inner_accuracies.append(acc)

        return mean(inner_accuracies)


    # ----------------------------
    # Repeated Nested 10x10 CV
    # ----------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    # Load data once (Dataset → First 10-cross validation)
    data = pd.read_csv('heart_disease.csv')
    df = pd.DataFrame(data)

    features = df.iloc[:, :-1]
    # Heart-disease dataset already uses 'target' as the label
    y_full = df['target']
    X_full = features

    # For sensitivity & specificity (assuming binary 0 / 1)
    positive_label = 1
    negative_label = 0

    for repeat in range(0, 9):
        print(f"\n🔁 Repeat {repeat} of 1000")

        # First 10-fold CV (outer)
        outer_cv = StratifiedKFold(
            n_splits=10,
            shuffle=True,
            random_state=repeat
        )

        outer_metrics = []

        for outer_train_idx, outer_test_idx in outer_cv.split(X_full, y_full):
            X_train_outer = X_full.iloc[outer_train_idx]
            y_train_outer = y_full.iloc[outer_train_idx]

            X_test_outer = X_full.iloc[outer_test_idx]
            y_test_outer = y_full.iloc[outer_test_idx]

            # ----- Second 10-fold CV (inner) for parameter tuning -----
            inner_scores = Parallel(n_jobs=-1)(
                delayed(inner_cv_score)(
                    X_train_outer, y_train_outer,
                    a, b, g,
                    inner_splits=10,
                    random_state=repeat
                )
                for (a, b, g) in grid_params
            )

            best_idx = int(np.argmax(inner_scores))
            best_alpha, best_beta, best_gamma = grid_params[best_idx]
            best_inner_acc = inner_scores[best_idx]

            # ----- Preprocessing + Feature Selection with best params -----
            X_train_outer_prep = preprocess_data(X_train_outer)
            X_test_outer_prep = preprocess_data(X_test_outer)

            best_features = feature_selection(
                X_train_outer_prep, y_train_outer,
                best_alpha, best_beta, best_gamma
            )

            X_train_sel = X_train_outer_prep[best_features]
            X_test_sel = X_test_outer_prep[best_features]

            # ----- ML Algorithm: Naïve Bayes -----
            model = MultinomialNB()
            model.fit(X_train_sel, y_train_outer)

            y_test_pred = model.predict(X_test_sel)
            y_test_prob = model.predict_proba(X_test_sel)[:, 1]

            # ----- Outer performance evaluation -----
            accuracy = accuracy_score(y_test_outer, y_test_pred)
            sensitivity = recall_score(
                y_test_outer, y_test_pred, pos_label=positive_label
            )
            specificity = recall_score(
                y_test_outer, y_test_pred, pos_label=negative_label
            )
            f1 = f1_score(
                y_test_outer, y_test_pred, pos_label=positive_label
            )

            fpr, tpr, _ = roc_curve(
                y_test_outer, y_test_prob, pos_label=positive_label
            )
            auc_val = auc(fpr, tpr)

            outer_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val,
                'best_inner_acc': best_inner_acc
            })

        # --- Aggregate outer metrics for this repeat ---
        mean_acc = mean([m['accuracy'] for m in outer_metrics])
        se_acc = sem([m['accuracy'] for m in outer_metrics])

        mean_sens = mean([m['sensitivity'] for m in outer_metrics])
        se_sens = sem([m['sensitivity'] for m in outer_metrics])

        mean_spec = mean([m['specificity'] for m in outer_metrics])
        se_spec = sem([m['specificity'] for m in outer_metrics])

        mean_f1 = mean([m['f1'] for m in outer_metrics])
        se_f1 = sem([m['f1'] for m in outer_metrics])

        mean_auc = mean([m['auc'] for m in outer_metrics])
        se_auc = sem([m['auc'] for m in outer_metrics])

        print(
            f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} | "
            f"Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} | "
            f"Specificity: {mean_spec:.4f} ± {se_spec:.4f} | "
            f"F1: {mean_f1:.4f} ± {se_f1:.4f} | "
            f"AUC: {mean_auc:.4f} ± {se_auc:.4f}"
        )

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # ----------------------------
    # Save Excel & Histograms
    # ----------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(results_df[column], bins=20,
                 edgecolor='black', orientation='horizontal')
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)  # Metric on y-axis
        plt.xlabel('Frequency')  # Frequency on x-axis
        plt.grid(True)
        plt.tight_layout()
        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter(
            'heart_disease_1000Repeats_Double10CV_GridSearch_Parallel.xlsx',
            engine='xlsxwriter'
    ) as writer:
        results_df.to_excel(writer, sheet_name='Results', index=False)
        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')

        row = 0
        col = 0
        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(row + 1, col, file,
                                   {'x_scale': 0.7, 'y_scale': 0.7})
            row += 20  # Adjust spacing

    print("\n✅ Excel file saved with results and embedded histograms: "
          "'heart_disease_1000Repeats_Double10CV_GridSearch_Parallel.xlsx'")

    # WA_Fn-UseC_-HR-Employee-Attrition_pipeline_double_10cv_gridsearch_parallel.py

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed

    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # ----------------------------
    # Utility Functions
    # ----------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * entropy(df[df[feature] == values[i]][target], alpha)
            for i in range(len(values))
        )
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * gini(df[df[feature] == values[i]][target], beta)
            for i in range(len(values))
        )
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    def preprocess_data(X):
        """
        Preprocessing (applied inside CV):
          - Mean imputation for numeric columns
          - Most-frequent imputation + label encoding for categorical columns
        """
        X = pd.DataFrame(X).copy()

        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])

            encoder = LabelEncoder()
            for col in categorical_cols:
                X[col] = encoder.fit_transform(X[col])

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        # Combine X and y and explicitly rename the target column
        df_temp = pd.concat(
            [X_train_fold.reset_index(drop=True),
             y_train_fold.reset_index(drop=True)],
            axis=1
        )
        df_temp = df_temp.rename(columns={df_temp.columns[-1]: 'target'})

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]  # Top 10 features


    # ----------------------------
    # Inner 10-fold CV (Second CV)
    # ----------------------------

    def inner_cv_score(X_train_outer, y_train_outer,
                       alpha, beta, gamma,
                       inner_splits=10, random_state=42):
        """
        Second 10-fold cross validation (inner loop).
        Returns mean accuracy across inner folds for (alpha, beta, gamma).
        """
        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state
        )

        inner_accuracies = []

        for inner_train_idx, inner_val_idx in inner_cv.split(X_train_outer, y_train_outer):
            X_inner_train = preprocess_data(X_train_outer.iloc[inner_train_idx])
            X_inner_val = preprocess_data(X_train_outer.iloc[inner_val_idx])

            y_inner_train = y_train_outer.iloc[inner_train_idx]
            y_inner_val = y_train_outer.iloc[inner_val_idx]

            selected_features = feature_selection(
                X_inner_train, y_inner_train, alpha, beta, gamma
            )

            X_inner_train_sel = X_inner_train[selected_features]
            X_inner_val_sel = X_inner_val[selected_features]

            model = MultinomialNB()
            model.fit(X_inner_train_sel, y_inner_train)
            y_inner_pred = model.predict(X_inner_val_sel)

            acc = accuracy_score(y_inner_val, y_inner_pred)
            inner_accuracies.append(acc)

        return mean(inner_accuracies)


    # ----------------------------
    # Repeated Nested 10x10 CV
    # ----------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    # Load dataset once (Dataset → First 10-cross validation)
    data = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df = pd.DataFrame(data)

    # Target is the Attrition column ("Yes"/"No")
    df['target'] = df['Churn']
    y_full = df['target']

    # Use all columns except target as features
    features = df.drop(columns=['target'])
    X_full = features

    # Define labels
    positive_label = 'Yes'
    negative_label = 'No'

    for repeat in range(0, 9):
        print(f"\n🔁 Repeat {repeat} of 1000")

        # First 10-fold CV (outer)
        outer_cv = StratifiedKFold(
            n_splits=10,
            shuffle=True,
            random_state=repeat
        )

        outer_metrics = []

        for outer_train_idx, outer_test_idx in outer_cv.split(X_full, y_full):
            X_train_outer = X_full.iloc[outer_train_idx]
            y_train_outer = y_full.iloc[outer_train_idx]

            X_test_outer = X_full.iloc[outer_test_idx]
            y_test_outer = y_full.iloc[outer_test_idx]

            # ----- Second 10-fold CV (inner) for parameter tuning -----
            inner_scores = Parallel(n_jobs=-1)(
                delayed(inner_cv_score)(
                    X_train_outer, y_train_outer,
                    a, b, g,
                    inner_splits=10,
                    random_state=repeat
                )
                for (a, b, g) in grid_params
            )

            best_idx = int(np.argmax(inner_scores))
            best_alpha, best_beta, best_gamma = grid_params[best_idx]
            best_inner_acc = inner_scores[best_idx]

            # ----- Preprocessing + Feature Selection with best params -----
            X_train_outer_prep = preprocess_data(X_train_outer)
            X_test_outer_prep = preprocess_data(X_test_outer)

            best_features = feature_selection(
                X_train_outer_prep, y_train_outer,
                best_alpha, best_beta, best_gamma
            )

            X_train_sel = X_train_outer_prep[best_features]
            X_test_sel = X_test_outer_prep[best_features]

            # ----- ML Algorithm: Naïve Bayes -----
            model = MultinomialNB()
            model.fit(X_train_sel, y_train_outer)

            y_test_pred = model.predict(X_test_sel)
            y_test_prob = model.predict_proba(X_test_sel)[:, 1]

            # ----- Outer performance evaluation -----
            accuracy = accuracy_score(y_test_outer, y_test_pred)
            sensitivity = recall_score(
                y_test_outer, y_test_pred, pos_label=positive_label
            )
            specificity = recall_score(
                y_test_outer, y_test_pred, pos_label=negative_label
            )
            f1 = f1_score(
                y_test_outer, y_test_pred, pos_label=positive_label
            )

            fpr, tpr, _ = roc_curve(
                y_test_outer, y_test_prob, pos_label=positive_label
            )
            auc_val = auc(fpr, tpr)

            outer_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val,
                'best_inner_acc': best_inner_acc
            })

        # --- Aggregate outer metrics for this repeat ---
        mean_acc = mean([m['accuracy'] for m in outer_metrics])
        se_acc = sem([m['accuracy'] for m in outer_metrics])

        mean_sens = mean([m['sensitivity'] for m in outer_metrics])
        se_sens = sem([m['sensitivity'] for m in outer_metrics])

        mean_spec = mean([m['specificity'] for m in outer_metrics])
        se_spec = sem([m['specificity'] for m in outer_metrics])

        mean_f1 = mean([m['f1'] for m in outer_metrics])
        se_f1 = sem([m['f1'] for m in outer_metrics])

        mean_auc = mean([m['auc'] for m in outer_metrics])
        se_auc = sem([m['auc'] for m in outer_metrics])

        print(
            f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} | "
            f"Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} | "
            f"Specificity: {mean_spec:.4f} ± {se_spec:.4f} | "
            f"F1: {mean_f1:.4f} ± {se_f1:.4f} | "
            f"AUC: {mean_auc:.4f} ± {se_auc:.4f}"
        )

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # ----------------------------
    # Save Excel & Histograms
    # ----------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(results_df[column], bins=20,
                 edgecolor='black', orientation='horizontal')
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)  # Metric on y-axis
        plt.xlabel('Frequency')  # Frequency on x-axis
        plt.grid(True)
        plt.tight_layout()
        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter(
            'WA_Fn-UseC_-HR-Employee-Attrition_1000Repeats_Double10CV_GridSearch_Parallel.xlsx',
            engine='xlsxwriter'
    ) as writer:
        results_df.to_excel(writer, sheet_name='Results', index=False)
        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')

        row = 0
        col = 0
        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(row + 1, col, file,
                                   {'x_scale': 0.7, 'y_scale': 0.7})
            row += 20  # Adjust spacing

    print("\n✅ Excel file saved with results and embedded histograms: "
          "'WA_Fn-UseC_-HR-Employee-Attrition_1000Repeats_Double10CV_GridSearch_Parallel.xlsx'")

    # survey_lung_cancer_pipeline_double_10cv_gridsearch_parallel.py

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed

    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # ----------------------------
    # Utility Functions
    # ----------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * entropy(df[df[feature] == values[i]][target], alpha)
            for i in range(len(values))
        )
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * gini(df[df[feature] == values[i]][target], beta)
            for i in range(len(values))
        )
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    def preprocess_data(X):
        """
        Preprocessing inside CV:
          - mean imputation for numeric columns
          - most-frequent imputation + label encoding for categorical columns
        """
        X = pd.DataFrame(X).copy()

        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer_num.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])

            encoder = LabelEncoder()
            for col in categorical_cols:
                X[col] = encoder.fit_transform(X[col])

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        # Concatenate and explicitly rename target column
        df_temp = pd.concat(
            [X_train_fold.reset_index(drop=True),
             y_train_fold.reset_index(drop=True)],
            axis=1
        )
        df_temp = df_temp.rename(columns={df_temp.columns[-1]: 'target'})

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]  # Top 10 features


    # ----------------------------
    # Inner 10-fold CV (Second CV)
    # ----------------------------

    def inner_cv_score(X_train_outer, y_train_outer,
                       alpha, beta, gamma,
                       inner_splits=10, random_state=42):
        """
        Second 10-fold cross validation (inner loop).
        Returns mean accuracy across inner folds for (alpha, beta, gamma).
        """
        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state
        )

        inner_accuracies = []

        for inner_train_idx, inner_val_idx in inner_cv.split(X_train_outer, y_train_outer):
            X_inner_train = preprocess_data(X_train_outer.iloc[inner_train_idx])
            X_inner_val = preprocess_data(X_train_outer.iloc[inner_val_idx])

            y_inner_train = y_train_outer.iloc[inner_train_idx]
            y_inner_val = y_train_outer.iloc[inner_val_idx]

            selected_features = feature_selection(
                X_inner_train, y_inner_train, alpha, beta, gamma
            )

            X_inner_train_sel = X_inner_train[selected_features]
            X_inner_val_sel = X_inner_val[selected_features]

            model = MultinomialNB()
            model.fit(X_inner_train_sel, y_inner_train)
            y_inner_pred = model.predict(X_inner_val_sel)

            acc = accuracy_score(y_inner_val, y_inner_pred)
            inner_accuracies.append(acc)

        return mean(inner_accuracies)


    # ----------------------------
    # Repeated Nested 10x10 CV
    # ----------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    # Load dataset once (Dataset → First 10-cross validation)
    data = pd.read_csv('survey lung cancer.csv')
    df = pd.DataFrame(data)

    # Target and features
    y_full = df['LUNG_CANCER']  # labels "YES" / "NO"
    X_full = df.drop(columns=['LUNG_CANCER'])

    positive_label = 'YES'
    negative_label = 'NO'

    for repeat in range(0, 9):
        print(f"\n🔁 Repeat {repeat} of 1000")

        # First 10-fold CV (outer)
        outer_cv = StratifiedKFold(
            n_splits=10,
            shuffle=True,
            random_state=repeat
        )

        outer_metrics = []

        for outer_train_idx, outer_test_idx in outer_cv.split(X_full, y_full):
            X_train_outer = X_full.iloc[outer_train_idx]
            y_train_outer = y_full.iloc[outer_train_idx]

            X_test_outer = X_full.iloc[outer_test_idx]
            y_test_outer = y_full.iloc[outer_test_idx]

            # ----- Second 10-fold CV (inner) for parameter tuning -----
            inner_scores = Parallel(n_jobs=-1)(
                delayed(inner_cv_score)(
                    X_train_outer, y_train_outer,
                    a, b, g,
                    inner_splits=10,
                    random_state=repeat
                )
                for (a, b, g) in grid_params
            )

            best_idx = int(np.argmax(inner_scores))
            best_alpha, best_beta, best_gamma = grid_params[best_idx]
            best_inner_acc = inner_scores[best_idx]

            # ----- Preprocessing + Feature Selection with best params -----
            X_train_outer_prep = preprocess_data(X_train_outer)
            X_test_outer_prep = preprocess_data(X_test_outer)

            best_features = feature_selection(
                X_train_outer_prep, y_train_outer,
                best_alpha, best_beta, best_gamma
            )

            X_train_sel = X_train_outer_prep[best_features]
            X_test_sel = X_test_outer_prep[best_features]

            # ----- ML Algorithm: Naïve Bayes -----
            model = MultinomialNB()
            model.fit(X_train_sel, y_train_outer)

            y_test_pred = model.predict(X_test_sel)
            # For simplicity assume class order [NO, YES] → prob of YES = column 1
            y_test_prob = model.predict_proba(X_test_sel)[:, 1]

            # ----- Outer performance evaluation -----
            accuracy = accuracy_score(y_test_outer, y_test_pred)
            sensitivity = recall_score(
                y_test_outer, y_test_pred, pos_label=positive_label
            )
            specificity = recall_score(
                y_test_outer, y_test_pred, pos_label=negative_label
            )
            f1 = f1_score(
                y_test_outer, y_test_pred, pos_label=positive_label
            )

            fpr, tpr, _ = roc_curve(
                y_test_outer, y_test_prob, pos_label=positive_label
            )
            auc_val = auc(fpr, tpr)

            outer_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val,
                'best_inner_acc': best_inner_acc
            })

        # --- Aggregate outer metrics for this repeat ---
        mean_acc = mean([m['accuracy'] for m in outer_metrics])
        se_acc = sem([m['accuracy'] for m in outer_metrics])

        mean_sens = mean([m['sensitivity'] for m in outer_metrics])
        se_sens = sem([m['sensitivity'] for m in outer_metrics])

        mean_spec = mean([m['specificity'] for m in outer_metrics])
        se_spec = sem([m['specificity'] for m in outer_metrics])

        mean_f1 = mean([m['f1'] for m in outer_metrics])
        se_f1 = sem([m['f1'] for m in outer_metrics])

        mean_auc = mean([m['auc'] for m in outer_metrics])
        se_auc = sem([m['auc'] for m in outer_metrics])

        print(
            f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} | "
            f"Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} | "
            f"Specificity: {mean_spec:.4f} ± {se_spec:.4f} | "
            f"F1: {mean_f1:.4f} ± {se_f1:.4f} | "
            f"AUC: {mean_auc:.4f} ± {se_auc:.4f}"
        )

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # ----------------------------
    # Save Excel & Histograms
    # ----------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(results_df[column], bins=20,
                 edgecolor='black', orientation='horizontal')
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)  # Metric on y-axis
        plt.xlabel('Frequency')  # Frequency on x-axis
        plt.grid(True)
        plt.tight_layout()
        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter(
            'survey lung cancer_1000Repeats_Double10CV_GridSearch_Parallel.xlsx',
            engine='xlsxwriter'
    ) as writer:
        results_df.to_excel(writer, sheet_name='Results', index=False)
        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')

        row = 0
        col = 0
        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(row + 1, col, file,
                                   {'x_scale': 0.7, 'y_scale': 0.7})
            row += 20  # Adjust spacing

    print("\n✅ Excel file saved with results and embedded histograms: "
          "'survey lung cancer_1000Repeats_Double10CV_GridSearch_Parallel.xlsx'")

    # Bank_Personal_Loan_Modelling_pipeline_double_10cv_gridsearch_parallel.py

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed

    from sklearn.model_selection import StratifiedKFold
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # ----------------------------
    # Utility Functions
    # ----------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * entropy(df[df[feature] == values[i]][target], alpha)
            for i in range(len(values))
        )
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * gini(df[df[feature] == values[i]][target], beta)
            for i in range(len(values))
        )
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    def preprocess_data(X):
        """
        Preprocessing for MultinomialNB:
          - Mean imputation for numeric columns
          - Discretize numeric columns into positive integer bins
          - Most-frequent imputation for categoricals
          - One-hot encode everything (non-negative features)
        """
        X = pd.DataFrame(X).copy()

        # Identify numeric and categorical
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        # Handle numeric
        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

            # Discretize numeric columns into positive bins
            for col in numeric_cols:
                X[col] = pd.cut(X[col], bins=5, labels=False).astype(int)

        # Handle categoricals
        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

        # One-hot encode to guarantee non-negative input
        X = pd.get_dummies(X, drop_first=True)

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        # Concatenate and rename target column
        df_temp = pd.concat(
            [X_train_fold.reset_index(drop=True),
             y_train_fold.reset_index(drop=True)],
            axis=1
        )
        df_temp = df_temp.rename(columns={df_temp.columns[-1]: 'target'})

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]  # Top 10 features


    # ----------------------------
    # Inner 10-fold CV (Second CV)
    # ----------------------------

    def inner_cv_score(X_train_outer, y_train_outer,
                       alpha, beta, gamma,
                       inner_splits=10, random_state=42):
        """
        Second 10-fold cross validation (inner loop).
        Returns mean accuracy across inner folds for (alpha, beta, gamma).
        """
        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state
        )

        inner_accuracies = []

        for inner_train_idx, inner_val_idx in inner_cv.split(X_train_outer, y_train_outer):
            X_inner_train = preprocess_data(X_train_outer.iloc[inner_train_idx])
            X_inner_val = preprocess_data(X_train_outer.iloc[inner_val_idx])

            y_inner_train = y_train_outer.iloc[inner_train_idx]
            y_inner_val = y_train_outer.iloc[inner_val_idx]

            selected_features = feature_selection(
                X_inner_train, y_inner_train, alpha, beta, gamma
            )

            X_inner_train_sel = X_inner_train[selected_features]
            X_inner_val_sel = X_inner_val[selected_features]

            model = MultinomialNB()
            model.fit(X_inner_train_sel, y_inner_train)
            y_inner_pred = model.predict(X_inner_val_sel)

            acc = accuracy_score(y_inner_val, y_inner_pred)
            inner_accuracies.append(acc)

        return mean(inner_accuracies)


    # ----------------------------
    # Repeated Nested 10x10 CV
    # ----------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    # Load dataset once (Dataset → First 10-cross validation)
    data = pd.read_csv('Bank_Personal_Loan_Modelling.csv')
    df = pd.DataFrame(data)

    # Target and features
    df['target'] = df['Personal Loan']
    y_full = df['target']
    X_full = df.drop(columns=['target'])

    # Binary labels 0/1
    positive_label = 1
    negative_label = 0

    for repeat in range(0, 9):
        print(f"\n🔁 Repeat {repeat} of 1000")

        # First 10-fold CV (outer)
        outer_cv = StratifiedKFold(
            n_splits=10,
            shuffle=True,
            random_state=repeat
        )

        outer_metrics = []

        for outer_train_idx, outer_test_idx in outer_cv.split(X_full, y_full):
            X_train_outer = X_full.iloc[outer_train_idx]
            y_train_outer = y_full.iloc[outer_train_idx]

            X_test_outer = X_full.iloc[outer_test_idx]
            y_test_outer = y_full.iloc[outer_test_idx]

            # ----- Second 10-fold CV (inner) for parameter tuning -----
            inner_scores = Parallel(n_jobs=-1)(
                delayed(inner_cv_score)(
                    X_train_outer, y_train_outer,
                    a, b, g,
                    inner_splits=10,
                    random_state=repeat
                )
                for (a, b, g) in grid_params
            )

            best_idx = int(np.argmax(inner_scores))
            best_alpha, best_beta, best_gamma = grid_params[best_idx]
            best_inner_acc = inner_scores[best_idx]

            # ----- Preprocessing + Feature Selection with best params -----
            X_train_outer_prep = preprocess_data(X_train_outer)
            X_test_outer_prep = preprocess_data(X_test_outer)

            best_features = feature_selection(
                X_train_outer_prep, y_train_outer,
                best_alpha, best_beta, best_gamma
            )

            X_train_sel = X_train_outer_prep[best_features]
            X_test_sel = X_test_outer_prep[best_features]

            # ----- ML Algorithm: Naïve Bayes -----
            model = MultinomialNB()
            model.fit(X_train_sel, y_train_outer)

            y_test_pred = model.predict(X_test_sel)
            # Assuming class order [0, 1] → prob of class 1 = column 1
            y_test_prob = model.predict_proba(X_test_sel)[:, 1]

            # ----- Outer performance evaluation -----
            accuracy = accuracy_score(y_test_outer, y_test_pred)
            sensitivity = recall_score(
                y_test_outer, y_test_pred, pos_label=positive_label
            )
            specificity = recall_score(
                y_test_outer, y_test_pred, pos_label=negative_label
            )
            f1 = f1_score(
                y_test_outer, y_test_pred, pos_label=positive_label
            )

            fpr, tpr, _ = roc_curve(
                y_test_outer, y_test_prob, pos_label=positive_label
            )
            auc_val = auc(fpr, tpr)

            outer_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val,
                'best_inner_acc': best_inner_acc
            })

        # --- Aggregate outer metrics for this repeat ---
        mean_acc = mean([m['accuracy'] for m in outer_metrics])
        se_acc = sem([m['accuracy'] for m in outer_metrics])

        mean_sens = mean([m['sensitivity'] for m in outer_metrics])
        se_sens = sem([m['sensitivity'] for m in outer_metrics])

        mean_spec = mean([m['specificity'] for m in outer_metrics])
        se_spec = sem([m['specificity'] for m in outer_metrics])

        mean_f1 = mean([m['f1'] for m in outer_metrics])
        se_f1 = sem([m['f1'] for m in outer_metrics])

        mean_auc = mean([m['auc'] for m in outer_metrics])
        se_auc = sem([m['auc'] for m in outer_metrics])

        print(
            f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} | "
            f"Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} | "
            f"Specificity: {mean_spec:.4f} ± {se_spec:.4f} | "
            f"F1: {mean_f1:.4f} ± {se_f1:.4f} | "
            f"AUC: {mean_auc:.4f} ± {se_auc:.4f}"
        )

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # ----------------------------
    # Save Excel & Histograms
    # ----------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(results_df[column], bins=20,
                 edgecolor='black', orientation='horizontal')
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)  # Metric on y-axis
        plt.xlabel('Frequency')  # Frequency on x-axis
        plt.grid(True)
        plt.tight_layout()
        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter(
            'Bank_Personal_Loan_Modelling_1000Repeats_Double10CV_GridSearch_Parallel.xlsx',
            engine='xlsxwriter'
    ) as writer:
        results_df.to_excel(writer, sheet_name='Results', index=False)
        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')

        row = 0
        col = 0
        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(row + 1, col, file,
                                   {'x_scale': 0.7, 'y_scale': 0.7})
            row += 20  # Adjust spacing

    print("\n✅ Excel file saved with results and embedded histograms: "
          "'Bank_Personal_Loan_Modelling_1000Repeats_Double10CV_GridSearch_Parallel.xlsx'")

    # online_shoppers_intention_pipeline_double_10cv_gridsearch_parallel.py

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed

    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # ----------------------------
    # Utility Functions
    # ----------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * entropy(df[df[feature] == values[i]][target], alpha)
            for i in range(len(values))
        )
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts))
            * gini(df[df[feature] == values[i]][target], beta)
            for i in range(len(values))
        )
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    def preprocess_data(X):
        """
        Preprocessing (inside CV):
          - mean imputation for numeric
          - most-frequent imputation + label encoding for categoricals
        """
        X = pd.DataFrame(X).copy()

        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

            encoder = LabelEncoder()
            for col in categorical_cols:
                X[col] = encoder.fit_transform(X[col])

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        # Combine and explicitly rename target column
        df_temp = pd.concat(
            [X_train_fold.reset_index(drop=True),
             y_train_fold.reset_index(drop=True)],
            axis=1
        )
        df_temp = df_temp.rename(columns={df_temp.columns[-1]: 'target'})

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]  # Top 10 features


    # ----------------------------
    # Inner 10-fold CV (Second CV)
    # ----------------------------

    def inner_cv_score(X_train_outer, y_train_outer,
                       alpha, beta, gamma,
                       inner_splits=10, random_state=42):
        """
        Second 10-fold cross validation (inner loop).
        Returns mean accuracy across inner folds for (alpha, beta, gamma).
        """
        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state
        )

        inner_accuracies = []

        for inner_train_idx, inner_val_idx in inner_cv.split(X_train_outer, y_train_outer):
            X_inner_train = preprocess_data(X_train_outer.iloc[inner_train_idx])
            X_inner_val = preprocess_data(X_train_outer.iloc[inner_val_idx])

            y_inner_train = y_train_outer.iloc[inner_train_idx]
            y_inner_val = y_train_outer.iloc[inner_val_idx]

            selected_features = feature_selection(
                X_inner_train, y_inner_train, alpha, beta, gamma
            )

            X_inner_train_sel = X_inner_train[selected_features]
            X_inner_val_sel = X_inner_val[selected_features]

            model = MultinomialNB()
            model.fit(X_inner_train_sel, y_inner_train)
            y_inner_pred = model.predict(X_inner_val_sel)

            acc = accuracy_score(y_inner_val, y_inner_pred)
            inner_accuracies.append(acc)

        return mean(inner_accuracies)


    # ----------------------------
    # Repeated Nested 10x10 CV
    # ----------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    # Load dataset once (Dataset → First 10-cross validation)
    data = pd.read_csv('online_shoppers_intention.csv')
    df = pd.DataFrame(data)

    # Target and features
    df['target'] = df['Revenue']  # boolean True / False
    y_full = df['target']
    X_full = df.drop(columns=['target'])

    positive_label = True
    negative_label = False

    for repeat in range(0, 1):
        print(f"\n🔁 Repeat {repeat} of 1000")

        # First 10-fold CV (outer)
        outer_cv = StratifiedKFold(
            n_splits=10,
            shuffle=True,
            random_state=repeat
        )

        outer_metrics = []

        for outer_train_idx, outer_test_idx in outer_cv.split(X_full, y_full):
            X_train_outer = X_full.iloc[outer_train_idx]
            y_train_outer = y_full.iloc[outer_train_idx]

            X_test_outer = X_full.iloc[outer_test_idx]
            y_test_outer = y_full.iloc[outer_test_idx]

            # ----- Second 10-fold CV (inner) for parameter tuning -----
            inner_scores = Parallel(n_jobs=-1)(
                delayed(inner_cv_score)(
                    X_train_outer, y_train_outer,
                    a, b, g,
                    inner_splits=10,
                    random_state=repeat
                )
                for (a, b, g) in grid_params
            )

            best_idx = int(np.argmax(inner_scores))
            best_alpha, best_beta, best_gamma = grid_params[best_idx]
            best_inner_acc = inner_scores[best_idx]

            # ----- Preprocessing + Feature Selection with best params -----
            X_train_outer_prep = preprocess_data(X_train_outer)
            X_test_outer_prep = preprocess_data(X_test_outer)

            best_features = feature_selection(
                X_train_outer_prep, y_train_outer,
                best_alpha, best_beta, best_gamma
            )

            X_train_sel = X_train_outer_prep[best_features]
            X_test_sel = X_test_outer_prep[best_features]

            # ----- ML Algorithm: Naïve Bayes -----
            model = MultinomialNB()
            model.fit(X_train_sel, y_train_outer)

            y_test_pred = model.predict(X_test_sel)
            # Assuming classes [False, True] → prob of True = column 1
            y_test_prob = model.predict_proba(X_test_sel)[:, 1]

            # ----- Outer performance evaluation -----
            accuracy = accuracy_score(y_test_outer, y_test_pred)
            sensitivity = recall_score(
                y_test_outer, y_test_pred, pos_label=positive_label
            )
            specificity = recall_score(
                y_test_outer, y_test_pred, pos_label=negative_label
            )
            f1 = f1_score(
                y_test_outer, y_test_pred, pos_label=positive_label
            )

            fpr, tpr, _ = roc_curve(
                y_test_outer, y_test_prob, pos_label=positive_label
            )
            auc_val = auc(fpr, tpr)

            outer_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val,
                'best_inner_acc': best_inner_acc
            })

        # --- Aggregate outer metrics for this repeat ---
        mean_acc = mean([m['accuracy'] for m in outer_metrics])
        se_acc = sem([m['accuracy'] for m in outer_metrics])

        mean_sens = mean([m['sensitivity'] for m in outer_metrics])
        se_sens = sem([m['sensitivity'] for m in outer_metrics])

        mean_spec = mean([m['specificity'] for m in outer_metrics])
        se_spec = sem([m['specificity'] for m in outer_metrics])

        mean_f1 = mean([m['f1'] for m in outer_metrics])
        se_f1 = sem([m['f1'] for m in outer_metrics])

        mean_auc = mean([m['auc'] for m in outer_metrics])
        se_auc = sem([m['auc'] for m in outer_metrics])

        print(
            f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} | "
            f"Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} | "
            f"Specificity: {mean_spec:.4f} ± {se_spec:.4f} | "
            f"F1: {mean_f1:.4f} ± {se_f1:.4f} | "
            f"AUC: {mean_auc:.4f} ± {se_auc:.4f}"
        )

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # ----------------------------
    # Save Excel & Histograms
    # ----------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(results_df[column], bins=20,
                 edgecolor='black', orientation='horizontal')
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)  # Metric on y-axis
        plt.xlabel('Frequency')  # Frequency on x-axis
        plt.grid(True)
        plt.tight_layout()
        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter(
            'online_shoppers_intention_1000Repeats_Double10CV_GridSearch_Parallel.xlsx',
            engine='xlsxwriter'
    ) as writer:
        results_df.to_excel(writer, sheet_name='Results', index=False)
        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')

        row = 0
        col = 0
        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(row + 1, col, file,
                                   {'x_scale': 0.7, 'y_scale': 0.7})
            row += 20  # Adjust spacing

    print("\n✅ Excel file saved with results and embedded histograms: "
          "'online_shoppers_intention_1000Repeats_Double10CV_GridSearch_Parallel.xlsx'")

    # UCI_Credit_Card_pipeline_repeat_gridsearch_parallel.py

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # ----------------------------
    # Utility Functions
    # ----------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts)) * entropy(df[df[feature] == values[i]][target], alpha)
            for i in range(len(values))
        )
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts)) * gini(df[df[feature] == values[i]][target], beta)
            for i in range(len(values))
        )
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    def preprocess_data(X):
        X = pd.DataFrame(X)

        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        # Impute & discretize numeric
        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])
            for col in numeric_cols:
                X[col] = pd.cut(X[col], bins=5, labels=False).astype(int)

        # Impute categorical
        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

        # One-hot encode
        X = pd.get_dummies(X, drop_first=True)

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        df_temp = pd.concat([X_train_fold.reset_index(drop=True),
                             y_train_fold.reset_index(drop=True)], axis=1)

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]  # Top 10


    def evaluate_params(X_train, y_train, X_val, y_val, alpha, beta, gamma):
        selected_features = feature_selection(X_train, y_train, alpha, beta, gamma)

        X_train_sel = X_train[selected_features]
        X_val_sel = X_val[selected_features]

        model = MultinomialNB()
        model.fit(X_train_sel, y_train)
        y_val_pred = model.predict(X_val_sel)

        acc = accuracy_score(y_val, y_val_pred)

        return {
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'features': selected_features,
            'score': acc
        }


    # ----------------------------
    # Repeated Experiment
    # ----------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    for repeat in range(0, 9):
        print(f"\n🔁 Repeat {repeat} of 1000")

        data = pd.read_csv('UCI_Credit_Card.csv')
        df = pd.DataFrame(data)

        features = df.iloc[:, :-1]
        df['target'] = df['default.payment.next.month']
        y = df['target']

        X_train_full, X_test, y_train_full, y_test = train_test_split(
            features, y, test_size=0.2, stratify=y, random_state=repeat
        )

        outer_cv = StratifiedKFold(n_splits=10)
        nested_metrics = []

        for train_index, val_index in outer_cv.split(X_train_full, y_train_full):
            X_train_fold, X_val_fold = X_train_full.iloc[train_index], X_train_full.iloc[val_index]
            y_train_fold, y_val_fold = y_train_full.iloc[train_index], y_train_full.iloc[val_index]

            X_train_fold = preprocess_data(X_train_fold)
            X_val_fold = preprocess_data(X_val_fold)

            grid_results = Parallel(n_jobs=-1)(
                delayed(evaluate_params)(X_train_fold, y_train_fold, X_val_fold, y_val_fold, a, b, g)
                for a, b, g in grid_params
            )

            best_result = max(grid_results, key=lambda x: x['score'])
            best_features = best_result['features']

            X_train_sel = X_train_fold[best_features]
            X_val_sel = X_val_fold[best_features]

            model = MultinomialNB()
            model.fit(X_train_sel, y_train_fold)

            y_val_pred = model.predict(X_val_sel)
            y_val_prob = model.predict_proba(X_val_sel)[:, 1]

            accuracy = accuracy_score(y_val_fold, y_val_pred)
            sensitivity = recall_score(y_val_fold, y_val_pred, pos_label=1)
            specificity = recall_score(y_val_fold, y_val_pred, pos_label=0)
            f1 = f1_score(y_val_fold, y_val_pred, pos_label=1)

            fpr, tpr, _ = roc_curve(y_val_fold, y_val_prob, pos_label=1)
            auc_val = auc(fpr, tpr)

            nested_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val
            })

        mean_acc = mean([m['accuracy'] for m in nested_metrics])
        se_acc = sem([m['accuracy'] for m in nested_metrics])
        mean_sens = mean([m['sensitivity'] for m in nested_metrics])
        se_sens = sem([m['sensitivity'] for m in nested_metrics])
        mean_spec = mean([m['specificity'] for m in nested_metrics])
        se_spec = sem([m['specificity'] for m in nested_metrics])
        mean_f1 = mean([m['f1'] for m in nested_metrics])
        se_f1 = sem([m['f1'] for m in nested_metrics])
        mean_auc = mean([m['auc'] for m in nested_metrics])
        se_auc = sem([m['auc'] for m in nested_metrics])

        print(
            f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} | "
            f"Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} | "
            f"Specificity: {mean_spec:.4f} ± {se_spec:.4f} | "
            f"F1: {mean_f1:.4f} ± {se_f1:.4f} | "
            f"AUC: {mean_auc:.4f} ± {se_auc:.4f}"
        )

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # ----------------------------
    # Save Excel & Histograms
    # ----------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(results_df[column], bins=20, color='skyblue', edgecolor='black', orientation='horizontal')
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)
        plt.xlabel('Frequency')
        plt.grid(True)
        plt.tight_layout()

        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()

        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter('UCI_Credit_Card_1000Repeats_GridSearch_Parallel.xlsx', engine='xlsxwriter') as writer:
        results_df.to_excel(writer, sheet_name='Results', index=False)
        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')

        row = 0
        col = 0
        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(row + 1, col, file, {'x_scale': 0.7, 'y_scale': 0.7})
            row += 20

    print(
        "\n✅ Excel file saved with results and embedded histograms: 'UCI_Credit_Card_1000Repeats_GridSearch_Parallel.xlsx'")

    # risk_factors_cervical_cancer_pipeline_repeat_gridsearch_parallel.py

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # --------------------------------------------------------
    # Utility Functions
    # --------------------------------------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum((counts[i] / sum(counts)) *
                       entropy(df[df[feature] == values[i]][target], alpha)
                       for i in range(len(values)))
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum((counts[i] / sum(counts)) *
                       gini(df[df[feature] == values[i]][target], beta)
                       for i in range(len(values)))
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    def preprocess_data(X):
        X = pd.DataFrame(X)

        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])
            encoder = LabelEncoder()
            for col in categorical_cols:
                X[col] = encoder.fit_transform(X[col])

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        df_temp = pd.concat([X_train_fold.reset_index(drop=True),
                             y_train_fold.reset_index(drop=True)], axis=1)
        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)

        return [f[0] for f in ranked[:10]]


    def evaluate_params(X_train, y_train, X_val, y_val, alpha, beta, gamma):
        selected_features = feature_selection(X_train, y_train, alpha, beta, gamma)

        X_train_sel = X_train[selected_features]
        X_val_sel = X_val[selected_features]

        model = MultinomialNB()
        model.fit(X_train_sel, y_train)

        y_val_pred = model.predict(X_val_sel)
        acc = accuracy_score(y_val, y_val_pred)

        return {
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'features': selected_features,
            'score': acc
        }


    # --------------------------------------------------------
    # Repeated Experiment
    # --------------------------------------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    for repeat in range(0, 9):

        print(f"\n🔁 Repeat {repeat} of 1000")

        data = pd.read_csv('risk_factors_cervical_cancer.csv')
        df = pd.DataFrame(data)

        features = df.iloc[:, :-1]
        df['target'] = df['Biopsy']
        y = df['target']

        X_train_full, X_test, y_train_full, y_test = train_test_split(
            features, y, test_size=0.2, stratify=y, random_state=repeat
        )

        outer_cv = StratifiedKFold(n_splits=10)
        nested_metrics = []

        for train_index, val_index in outer_cv.split(X_train_full, y_train_full):
            X_train_fold, X_val_fold = (
                X_train_full.iloc[train_index],
                X_train_full.iloc[val_index]
            )
            y_train_fold, y_val_fold = (
                y_train_full.iloc[train_index],
                y_train_full.iloc[val_index]
            )

            X_train_fold = preprocess_data(X_train_fold)
            X_val_fold = preprocess_data(X_val_fold)

            grid_results = Parallel(n_jobs=-1)(
                delayed(evaluate_params)(X_train_fold, y_train_fold,
                                         X_val_fold, y_val_fold, a, b, g)
                for a, b, g in grid_params
            )

            best_result = max(grid_results, key=lambda x: x['score'])
            best_features = best_result['features']

            X_train_sel = X_train_fold[best_features]
            X_val_sel = X_val_fold[best_features]

            model = MultinomialNB()
            model.fit(X_train_sel, y_train_fold)

            y_val_pred = model.predict(X_val_sel)
            y_val_prob = model.predict_proba(X_val_sel)[:, 1]

            accuracy = accuracy_score(y_val_fold, y_val_pred)
            sensitivity = recall_score(y_val_fold, y_val_pred, pos_label=1)
            specificity = recall_score(y_val_fold, y_val_pred, pos_label=0)
            f1 = f1_score(y_val_fold, y_val_pred, pos_label=1)

            fpr, tpr, _ = roc_curve(y_val_fold, y_val_prob, pos_label=1)
            auc_val = auc(fpr, tpr)

            nested_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val
            })

        mean_acc = mean([m['accuracy'] for m in nested_metrics])
        se_acc = sem([m['accuracy'] for m in nested_metrics])

        mean_sens = mean([m['sensitivity'] for m in nested_metrics])
        se_sens = sem([m['sensitivity'] for m in nested_metrics])

        mean_spec = mean([m['specificity'] for m in nested_metrics])
        se_spec = sem([m['specificity'] for m in nested_metrics])

        mean_f1 = mean([m['f1'] for m in nested_metrics])
        se_f1 = sem([m['f1'] for m in nested_metrics])

        mean_auc = mean([m['auc'] for m in nested_metrics])
        se_auc = sem([m['auc'] for m in nested_metrics])

        print(f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} "
              f"| Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} "
              f"| Specificity: {mean_spec:.4f} ± {se_spec:.4f} "
              f"| F1: {mean_f1:.4f} ± {se_f1:.4f} "
              f"| AUC: {mean_auc:.4f} ± {se_auc:.4f}")

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # --------------------------------------------------------
    # Save Excel & Histograms
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(results_df[column], bins=20,
                 color='skyblue', edgecolor='black',
                 orientation='horizontal')
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)
        plt.xlabel('Frequency')
        plt.grid(True)
        plt.tight_layout()
        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter('risk_factors_cervical_cancer_1000Repeats_GridSearch_Parallel.xlsx',
                        engine='xlsxwriter') as writer:

        results_df.to_excel(writer, sheet_name='Results', index=False)

        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')

        row = 0
        col = 0

        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(row + 1, col, file,
                                   {'x_scale': 0.7, 'y_scale': 0.7})
            row += 20

    print("\n✅ Excel file saved with results and embedded histograms: "
          "'risk_factors_cervical_cancer_1000Repeats_GridSearch_Parallel.xlsx'")

    # spambase_pipeline_repeat_gridsearch_parallel.py

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # --------------------------------------------------------
    # Utility Functions
    # --------------------------------------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum((counts[i] / sum(counts)) *
                       entropy(df[df[feature] == values[i]][target], alpha)
                       for i in range(len(values)))
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum((counts[i] / sum(counts)) *
                       gini(df[df[feature] == values[i]][target], beta)
                       for i in range(len(values)))
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    def preprocess_data(X):
        X = pd.DataFrame(X)
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            X[numeric_cols] = SimpleImputer(strategy='mean').fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            X[categorical_cols] = SimpleImputer(strategy='most_frequent').fit_transform(X[categorical_cols])
            encoder = LabelEncoder()
            for col in categorical_cols:
                X[col] = encoder.fit_transform(X[col])

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        df_temp = pd.concat([X_train_fold.reset_index(drop=True),
                             y_train_fold.reset_index(drop=True)], axis=1)

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]


    def evaluate_params(X_train, y_train, X_val, y_val, alpha, beta, gamma):
        selected_features = feature_selection(X_train, y_train, alpha, beta, gamma)

        X_train_sel = X_train[selected_features]
        X_val_sel = X_val[selected_features]

        model = MultinomialNB()
        model.fit(X_train_sel, y_train)

        y_val_pred = model.predict(X_val_sel)
        acc = accuracy_score(y_val, y_val_pred)

        return {
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'features': selected_features,
            'score': acc
        }


    # --------------------------------------------------------
    # Repeated Experiment
    # --------------------------------------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    for repeat in range(0, 9):

        print(f"\n🔁 Repeat {repeat} of 1000")

        data = pd.read_csv('spambase.csv')
        df = pd.DataFrame(data)

        features = df.iloc[:, :-1]
        df['target'] = df['spam']
        y = df['target']

        X_train_full, X_test, y_train_full, y_test = train_test_split(
            features, y, test_size=0.2, stratify=y, random_state=repeat
        )

        outer_cv = StratifiedKFold(n_splits=10)
        nested_metrics = []

        for train_index, val_index in outer_cv.split(X_train_full, y_train_full):
            X_train_fold, X_val_fold = (
                X_train_full.iloc[train_index],
                X_train_full.iloc[val_index]
            )
            y_train_fold, y_val_fold = (
                y_train_full.iloc[train_index],
                y_train_full.iloc[val_index]
            )

            X_train_fold = preprocess_data(X_train_fold)
            X_val_fold = preprocess_data(X_val_fold)

            grid_results = Parallel(n_jobs=-1)(
                delayed(evaluate_params)(X_train_fold, y_train_fold,
                                         X_val_fold, y_val_fold, a, b, g)
                for a, b, g in grid_params
            )

            best_result = max(grid_results, key=lambda x: x['score'])
            best_features = best_result['features']

            X_train_sel = X_train_fold[best_features]
            X_val_sel = X_val_fold[best_features]

            model = MultinomialNB()
            model.fit(X_train_sel, y_train_fold)

            y_val_pred = model.predict(X_val_sel)
            y_val_prob = model.predict_proba(X_val_sel)[:, 1]

            accuracy = accuracy_score(y_val_fold, y_val_pred)
            sensitivity = recall_score(y_val_fold, y_val_pred, pos_label=1)
            specificity = recall_score(y_val_fold, y_val_pred, pos_label=0)
            f1 = f1_score(y_val_fold, y_val_pred, pos_label=1)

            fpr, tpr, _ = roc_curve(y_val_fold, y_val_prob, pos_label=1)
            auc_val = auc(fpr, tpr)

            nested_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val
            })

        mean_acc = mean([m['accuracy'] for m in nested_metrics])
        se_acc = sem([m['accuracy'] for m in nested_metrics])

        mean_sens = mean([m['sensitivity'] for m in nested_metrics])
        se_sens = sem([m['sensitivity'] for m in nested_metrics])

        mean_spec = mean([m['specificity'] for m in nested_metrics])
        se_spec = sem([m['specificity'] for m in nested_metrics])

        mean_f1 = mean([m['f1'] for m in nested_metrics])
        se_f1 = sem([m['f1'] for m in nested_metrics])

        mean_auc = mean([m['auc'] for m in nested_metrics])
        se_auc = sem([m['auc'] for m in nested_metrics])

        print(f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} "
              f"| Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} "
              f"| Specificity: {mean_spec:.4f} ± {se_spec:.4f} "
              f"| F1: {mean_f1:.4f} ± {se_f1:.4f} "
              f"| AUC: {mean_auc:.4f} ± {se_auc:.4f}")

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # --------------------------------------------------------
    # Save Excel & Histograms
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(results_df[column], bins=20,
                 color='skyblue', edgecolor='black',
                 orientation='horizontal')
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)
        plt.xlabel('Frequency')
        plt.grid(True)
        plt.tight_layout()
        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter('spambase_1000Repeats_GridSearch_Parallel.xlsx',
                        engine='xlsxwriter') as writer:

        results_df.to_excel(writer, sheet_name='Results', index=False)

        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')

        row = 0
        col = 0

        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(row + 1, col, file,
                                   {'x_scale': 0.7, 'y_scale': 0.7})
            row += 20

    print("\n✅ Excel file saved with results and embedded histograms: "
          "'spambase_1000Repeats_GridSearch_Parallel.xlsx'")

    # TUANDROMD_pipeline_repeat_gridsearch_parallel.py

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # --------------------------------------------------------
    # Utility Functions
    # --------------------------------------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum((counts[i] / sum(counts)) *
                       entropy(df[df[feature] == values[i]][target], alpha)
                       for i in range(len(values)))
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum((counts[i] / sum(counts)) *
                       gini(df[df[feature] == values[i]][target], beta)
                       for i in range(len(values)))
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    def preprocess_data(X):
        X = pd.DataFrame(X)
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        if len(numeric_cols) > 0:
            X[numeric_cols] = SimpleImputer(strategy='mean').fit_transform(X[numeric_cols])

        if len(categorical_cols) > 0:
            X[categorical_cols] = SimpleImputer(strategy='most_frequent').fit_transform(X[categorical_cols])
            encoder = LabelEncoder()
            for col in categorical_cols:
                X[col] = encoder.fit_transform(X[col])

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        df_temp = pd.concat([X_train_fold.reset_index(drop=True),
                             y_train_fold.reset_index(drop=True)], axis=1)

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]


    def evaluate_params(X_train, y_train, X_val, y_val, alpha, beta, gamma):
        selected_features = feature_selection(X_train, y_train, alpha, beta, gamma)
        X_train_sel = X_train[selected_features]
        X_val_sel = X_val[selected_features]

        model = MultinomialNB()
        model.fit(X_train_sel, y_train)
        y_val_pred = model.predict(X_val_sel)
        acc = accuracy_score(y_val, y_val_pred)

        return {
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'features': selected_features,
            'score': acc
        }


    # --------------------------------------------------------
    # Repeated Experiment
    # --------------------------------------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    for repeat in range(0, 9):

        print(f"\n🔁 Repeat {repeat} of 1000")

        data = pd.read_csv('TUANDROMD.csv')
        df = pd.DataFrame(data)

        features = df.iloc[:, :-1]
        df['target'] = df['Label']
        y = df['target']

        X_train_full, X_test, y_train_full, y_test = train_test_split(
            features, y, test_size=0.2, stratify=y, random_state=repeat
        )

        outer_cv = StratifiedKFold(n_splits=10)
        nested_metrics = []

        for train_index, val_index in outer_cv.split(X_train_full, y_train_full):
            X_train_fold = preprocess_data(X_train_full.iloc[train_index])
            X_val_fold = preprocess_data(X_train_full.iloc[val_index])
            y_train_fold = y_train_full.iloc[train_index]
            y_val_fold = y_train_full.iloc[val_index]

            grid_results = Parallel(n_jobs=-1)(
                delayed(evaluate_params)(X_train_fold, y_train_fold,
                                         X_val_fold, y_val_fold, a, b, g)
                for a, b, g in grid_params
            )

            best_result = max(grid_results, key=lambda x: x['score'])
            best_features = best_result['features']

            X_train_sel = X_train_fold[best_features]
            X_val_sel = X_val_fold[best_features]

            model = MultinomialNB()
            model.fit(X_train_sel, y_train_fold)

            y_val_pred = model.predict(X_val_sel)
            y_val_prob = model.predict_proba(X_val_sel)[:, 1]

            accuracy = accuracy_score(y_val_fold, y_val_pred)
            sensitivity = recall_score(y_val_fold, y_val_pred, pos_label=1)
            specificity = recall_score(y_val_fold, y_val_pred, pos_label=0)
            f1 = f1_score(y_val_fold, y_val_pred, pos_label=1)

            fpr, tpr, _ = roc_curve(y_val_fold, y_val_prob, pos_label=1)
            auc_val = auc(fpr, tpr)

            nested_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val
            })

        mean_acc = mean([m['accuracy'] for m in nested_metrics])
        se_acc = sem([m['accuracy'] for m in nested_metrics])

        mean_sens = mean([m['sensitivity'] for m in nested_metrics])
        se_sens = sem([m['sensitivity'] for m in nested_metrics])

        mean_spec = mean([m['specificity'] for m in nested_metrics])
        se_spec = sem([m['specificity'] for m in nested_metrics])

        mean_f1 = mean([m['f1'] for m in nested_metrics])
        se_f1 = sem([m['f1'] for m in nested_metrics])

        mean_auc = mean([m['auc'] for m in nested_metrics])
        se_auc = sem([m['auc'] for m in nested_metrics])

        print(f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} "
              f"| Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} "
              f"| Specificity: {mean_spec:.4f} ± {se_spec:.4f} "
              f"| F1: {mean_f1:.4f} ± {se_f1:.4f} "
              f"| AUC: {mean_auc:.4f} ± {se_auc:.4f}")

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # --------------------------------------------------------
    # Save Excel & Histograms
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(results_df[column], bins=20,
                 color='skyblue', edgecolor='black',
                 orientation='horizontal')
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)
        plt.xlabel('Frequency')
        plt.grid(True)
        plt.tight_layout()
        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter('TUANDROMD_1000Repeats_GridSearch_Parallel.xlsx',
                        engine='xlsxwriter') as writer:

        results_df.to_excel(writer, sheet_name='Results', index=False)

        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')

        row = 0
        col = 0

        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(row + 1, col, file,
                                   {'x_scale': 0.7, 'y_scale': 0.7})
            row += 20

    print("\n✅ Excel file saved with results and embedded histograms: "
          "'TUANDROMD_1000Repeats_GridSearch_Parallel.xlsx'")

    # DIA_trainingset_RDKit_descriptors_pipeline_repeat_gridsearch_parallel.py
    # -*- coding: utf-8 -*-

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # --------------------------------------------------------
    # Utility Functions
    # --------------------------------------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts)) *
            entropy(df[df[feature] == values[i]][target], alpha)
            for i in range(len(values))
        )
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts)) *
            gini(df[df[feature] == values[i]][target], beta)
            for i in range(len(values))
        )
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    # --------------------------------------------------------
    # Preprocessing (MultinomialNB-compatible)
    # --------------------------------------------------------

    def preprocess_data(X):
        """
        Preprocessing for MultinomialNB:
          - mean imputation for numeric
          - shift numeric columns to be non-negative (min = 0)
          - most-frequent imputation for categoricals
          - label-encode categoricals (0..n-1, non-negative)
        """
        X = pd.DataFrame(X).copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        # Numeric: impute + shift to non-negative
        if len(numeric_cols) > 0:
            num_imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = num_imputer.fit_transform(X[numeric_cols])

            # Ensure no negative values: shift each column so min is 0
            min_vals = X[numeric_cols].min()
            X[numeric_cols] = X[numeric_cols] - min_vals

        # Categorical: impute + label encode
        if len(categorical_cols) > 0:
            cat_imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = cat_imputer.fit_transform(X[categorical_cols])

            encoder = LabelEncoder()
            for col in categorical_cols:
                X[col] = encoder.fit_transform(X[col])

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        df_temp = pd.concat([
            X_train_fold.reset_index(drop=True),
            y_train_fold.reset_index(drop=True)
        ], axis=1)

        # y_train_fold should have name 'target' already; if not, enforce:
        if df_temp.columns[-1] != 'target':
            df_temp = df_temp.rename(columns={df_temp.columns[-1]: 'target'})

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))
        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]


    def evaluate_params(X_train, y_train, X_val, y_val, alpha, beta, gamma):
        selected_features = feature_selection(X_train, y_train, alpha, beta, gamma)
        X_train_sel = X_train[selected_features]
        X_val_sel = X_val[selected_features]

        # At this point, preprocess_data has guaranteed non-negative features
        model = MultinomialNB()
        model.fit(X_train_sel, y_train)
        y_val_pred = model.predict(X_val_sel)
        acc = accuracy_score(y_val, y_val_pred)

        return {
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'features': selected_features,
            'score': acc
        }


    # --------------------------------------------------------
    # Repeated Experiment
    # --------------------------------------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    for repeat in range(0, 9):
        print("\nRepeat {} of 1000".format(repeat))

        data = pd.read_csv('DIA_trainingset_RDKit_descriptors.csv')
        df = pd.DataFrame(data)

        features = df.iloc[:, :-1]
        df['target'] = df['Label']
        y = df['target']

        X_train_full, X_test, y_train_full, y_test = train_test_split(
            features, y, test_size=0.2, stratify=y, random_state=repeat
        )

        outer_cv = StratifiedKFold(n_splits=10)
        nested_metrics = []

        for train_index, val_index in outer_cv.split(X_train_full, y_train_full):
            X_train_fold_raw = X_train_full.iloc[train_index]
            X_val_fold_raw = X_train_full.iloc[val_index]
            y_train_fold = y_train_full.iloc[train_index]
            y_val_fold = y_train_full.iloc[val_index]

            # Apply preprocessing (non-negative guarantee happens here)
            X_train_fold = preprocess_data(X_train_fold_raw)
            X_val_fold = preprocess_data(X_val_fold_raw)

            # Grid search in parallel
            grid_results = Parallel(n_jobs=-1)(
                delayed(evaluate_params)(
                    X_train_fold, y_train_fold, X_val_fold, y_val_fold, a, b, g
                )
                for a, b, g in grid_params
            )

            best_result = max(grid_results, key=lambda x: x['score'])
            best_features = best_result['features']

            X_train_sel = X_train_fold[best_features]
            X_val_sel = X_val_fold[best_features]

            model = MultinomialNB()
            model.fit(X_train_sel, y_train_fold)
            y_val_pred = model.predict(X_val_sel)
            y_val_prob = model.predict_proba(X_val_sel)[:, 1]

            accuracy = accuracy_score(y_val_fold, y_val_pred)
            sensitivity = recall_score(y_val_fold, y_val_pred, pos_label=1)
            specificity = recall_score(y_val_fold, y_val_pred, pos_label=0)
            f1 = f1_score(y_val_fold, y_val_pred, pos_label=1)
            fpr, tpr, _ = roc_curve(y_val_fold, y_val_prob, pos_label=1)
            auc_val = auc(fpr, tpr)

            nested_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val
            })

        mean_acc = mean([m['accuracy'] for m in nested_metrics])
        se_acc = sem([m['accuracy'] for m in nested_metrics])
        mean_sens = mean([m['sensitivity'] for m in nested_metrics])
        se_sens = sem([m['sensitivity'] for m in nested_metrics])
        mean_spec = mean([m['specificity'] for m in nested_metrics])
        se_spec = sem([m['specificity'] for m in nested_metrics])
        mean_f1 = mean([m['f1'] for m in nested_metrics])
        se_f1 = sem([m['f1'] for m in nested_metrics])
        mean_auc = mean([m['auc'] for m in nested_metrics])
        se_auc = sem([m['auc'] for m in nested_metrics])

        print(
            "  Accuracy: {:.4f} +/- {:.4f} | "
            "Sensitivity: {:.4f} +/- {:.4f} | "
            "Specificity: {:.4f} +/- {:.4f} | "
            "F1: {:.4f} +/- {:.4f} | "
            "AUC: {:.4f} +/- {:.4f}".format(
                mean_acc, se_acc,
                mean_sens, se_sens,
                mean_spec, se_spec,
                mean_f1, se_f1,
                mean_auc, se_auc
            )
        )

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # --------------------------------------------------------
    # Save Excel & Histograms
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(
            results_df[column], bins=20,
            edgecolor='black',
            orientation='horizontal'
        )
        plt.title('Histogram of {} Across 1000 Repeats'.format(label))
        plt.ylabel(label)
        plt.xlabel('Frequency')
        plt.grid(True)
        plt.tight_layout()
        filename = 'Histogram_{}.png'.format(label.replace(" ", "_"))
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\nHistograms saved as PNG files.")

    with pd.ExcelWriter(
            'DIA_trainingset_RDKit_descriptors_1000Repeats_GridSearch_Parallel.xlsx',
            engine='xlsxwriter'
    ) as writer:
        results_df.to_excel(writer, sheet_name='Results', index=False)
        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')
        row = 0
        col = 0
        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(
                row + 1, col, file,
                {'x_scale': 0.7, 'y_scale': 0.7}
            )
            row += 20

    print(
        "\nExcel file saved with results and embedded histograms: "
        "'DIA_trainingset_RDKit_descriptors_1000Repeats_GridSearch_Parallel.xlsx'"
    )

    # bank-full_pipeline_repeat_gridsearch_parallel.py
    # -*- coding: utf-8 -*-

    import pandas as pd
    import numpy as np
    from itertools import product
    from joblib import Parallel, delayed
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc
    from numpy import mean
    from scipy.stats import sem
    import matplotlib.pyplot as plt
    import xlsxwriter


    # --------------------------------------------------------
    # Utility Functions
    # --------------------------------------------------------

    def entropy(column, alpha=0.6):
        _, counts = np.unique(column, return_counts=True)
        ent = -sum((c / len(column)) * np.log2(c / len(column)) for c in counts if c > 0)
        return ent ** alpha


    def gini(column, beta=0.9):
        _, counts = np.unique(column, return_counts=True)
        gini_value = 1 - sum((c / len(column)) ** 2 for c in counts)
        return gini_value ** beta


    def information_gain(df, feature, target, alpha):
        total = entropy(df[target], alpha)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts)) *
            entropy(df[df[feature] == values[i]][target], alpha)
            for i in range(len(values))
        )
        return total - weighted


    def gini_gain(df, feature, target, beta):
        total = gini(df[target], beta)
        values, counts = np.unique(df[feature], return_counts=True)
        weighted = sum(
            (counts[i] / sum(counts)) *
            gini(df[df[feature] == values[i]][target], beta)
            for i in range(len(values))
        )
        return total - weighted


    def combined_score(df, feature, target, alpha, beta, gamma):
        ig = information_gain(df, feature, target, alpha)
        gg = gini_gain(df, feature, target, beta)
        return (ig + gg) ** gamma


    # --------------------------------------------------------
    # Preprocessing (MultinomialNB-compatible)
    # --------------------------------------------------------

    def preprocess_data(X):
        """
        Preprocessing suitable for MultinomialNB:
          - mean imputation for numeric
          - discretize numeric into positive integer bins
          - most-frequent imputation for categoricals
          - one-hot encode everything (non-negative matrix)
        """
        X = pd.DataFrame(X).copy()
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=[object]).columns

        # Numeric: impute + discretize
        if len(numeric_cols) > 0:
            imputer = SimpleImputer(strategy='mean')
            X[numeric_cols] = imputer.fit_transform(X[numeric_cols])
            # Discretize numeric features for multinomial NB
            for col in numeric_cols:
                X[col] = pd.cut(X[col], bins=5, labels=False).astype(int)

        # Categorical: impute most frequent
        if len(categorical_cols) > 0:
            imputer = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer.fit_transform(X[categorical_cols])

        # One-hot encode to ensure non-negative NB-compatible matrix
        X = pd.get_dummies(X, drop_first=True)

        return X


    def feature_selection(X_train_fold, y_train_fold, alpha, beta, gamma):
        df_temp = pd.concat([
            X_train_fold.reset_index(drop=True),
            y_train_fold.reset_index(drop=True)
        ], axis=1)

        # Ensure the last column is named 'target'
        if df_temp.columns[-1] != 'target':
            df_temp = df_temp.rename(columns={df_temp.columns[-1]: 'target'})

        scores = []
        for feature in X_train_fold.columns:
            cs = combined_score(df_temp, feature, 'target', alpha, beta, gamma)
            scores.append((feature, cs))
        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return [f[0] for f in ranked[:10]]


    def evaluate_params(X_train, y_train, X_val, y_val, alpha, beta, gamma):
        selected_features = feature_selection(X_train, y_train, alpha, beta, gamma)
        X_train_sel = X_train[selected_features]
        X_val_sel = X_val[selected_features]

        model = MultinomialNB()
        model.fit(X_train_sel, y_train)
        y_val_pred = model.predict(X_val_sel)
        acc = accuracy_score(y_val, y_val_pred)

        return {
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
            'features': selected_features,
            'score': acc
        }


    # --------------------------------------------------------
    # Repeated Experiment
    # --------------------------------------------------------

    grid_values = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    grid_params = list(product(grid_values, grid_values, grid_values))

    all_repeats = []

    for repeat in range(0, 9):
        print(f"\nRepeat {repeat} of 1000")

        data = pd.read_csv('bank-full.csv')
        df = pd.DataFrame(data)

        # In the bank dataset, 'y' is the label
        df['target'] = df['y']
        y = df['target']
        # Use all other columns as features
        features = df.drop(columns=['target'])

        X_train_full, X_test, y_train_full, y_test = train_test_split(
            features, y, test_size=0.2, stratify=y, random_state=repeat
        )

        outer_cv = StratifiedKFold(n_splits=10)
        nested_metrics = []

        for train_index, val_index in outer_cv.split(X_train_full, y_train_full):
            # Raw splits
            X_train_raw = X_train_full.iloc[train_index]
            X_val_raw = X_train_full.iloc[val_index]
            y_train_fold = y_train_full.iloc[train_index]
            y_val_fold = y_train_full.iloc[val_index]

            # Preprocess separately
            X_train_fold = preprocess_data(X_train_raw)
            X_val_fold = preprocess_data(X_val_raw)

            # IMPORTANT: align validation columns to training columns
            X_val_fold = X_val_fold.reindex(columns=X_train_fold.columns, fill_value=0)

            # Parallel grid search
            grid_results = Parallel(n_jobs=-1)(
                delayed(evaluate_params)(
                    X_train_fold, y_train_fold, X_val_fold, y_val_fold, a, b, g
                )
                for a, b, g in grid_params
            )

            best_result = max(grid_results, key=lambda x: x['score'])
            best_features = best_result['features']

            X_train_sel = X_train_fold[best_features]
            X_val_sel = X_val_fold[best_features]

            model = MultinomialNB()
            model.fit(X_train_sel, y_train_fold)
            y_val_pred = model.predict(X_val_sel)
            y_val_prob = model.predict_proba(X_val_sel)[:, 1]

            accuracy = accuracy_score(y_val_fold, y_val_pred)
            sensitivity = recall_score(y_val_fold, y_val_pred, pos_label='yes')
            specificity = recall_score(y_val_fold, y_val_pred, pos_label='no')
            f1 = f1_score(y_val_fold, y_val_pred, pos_label='yes')
            fpr, tpr, _ = roc_curve(y_val_fold, y_val_prob, pos_label='yes')
            auc_val = auc(fpr, tpr)

            nested_metrics.append({
                'accuracy': accuracy,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'f1': f1,
                'auc': auc_val
            })

        mean_acc = mean([m['accuracy'] for m in nested_metrics])
        se_acc = sem([m['accuracy'] for m in nested_metrics])
        mean_sens = mean([m['sensitivity'] for m in nested_metrics])
        se_sens = sem([m['sensitivity'] for m in nested_metrics])
        mean_spec = mean([m['specificity'] for m in nested_metrics])
        se_spec = sem([m['specificity'] for m in nested_metrics])
        mean_f1 = mean([m['f1'] for m in nested_metrics])
        se_f1 = sem([m['f1'] for m in nested_metrics])
        mean_auc = mean([m['auc'] for m in nested_metrics])
        se_auc = sem([m['auc'] for m in nested_metrics])

        print(
            f"  Accuracy: {mean_acc:.4f} ± {se_acc:.4f} | "
            f"Sensitivity: {mean_sens:.4f} ± {se_sens:.4f} | "
            f"Specificity: {mean_spec:.4f} ± {se_spec:.4f} | "
            f"F1: {mean_f1:.4f} ± {se_f1:.4f} | "
            f"AUC: {mean_auc:.4f} ± {se_auc:.4f}"
        )

        all_repeats.append({
            'Repeat': repeat,
            'Mean Accuracy': mean_acc,
            'SE Accuracy': se_acc,
            'Mean Sensitivity': mean_sens,
            'SE Sensitivity': se_sens,
            'Mean Specificity': mean_spec,
            'SE Specificity': se_spec,
            'Mean F1': mean_f1,
            'SE F1': se_f1,
            'Mean AUC': mean_auc,
            'SE AUC': se_auc
        })

    # --------------------------------------------------------
    # Save Excel & Histograms
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_repeats)

    metrics = [
        ('Mean Accuracy', 'Accuracy'),
        ('Mean Sensitivity', 'Sensitivity'),
        ('Mean Specificity', 'Specificity'),
        ('Mean F1', 'F1 Score'),
        ('Mean AUC', 'AUC')
    ]

    histogram_files = []

    for column, label in metrics:
        plt.figure(figsize=(8, 6))
        plt.hist(
            results_df[column], bins=20,
            edgecolor='black',
            orientation='horizontal'
        )
        plt.title(f'Histogram of {label} Across 1000 Repeats')
        plt.ylabel(label)  # metric on y-axis
        plt.xlabel('Frequency')  # frequency on x-axis
        plt.grid(True)
        plt.tight_layout()
        filename = f'Histogram_{label.replace(" ", "_")}.png'
        plt.savefig(filename)
        plt.close()
        histogram_files.append((filename, label))

    print("\n✅ Histograms saved as PNG files.")

    with pd.ExcelWriter(
            'bank-full_1000Repeats_GridSearch_Parallel.xlsx',
            engine='xlsxwriter'
    ) as writer:
        results_df.to_excel(writer, sheet_name='Results', index=False)
        workbook = writer.book
        worksheet = workbook.add_worksheet('Histograms')
        row = 0
        col = 0
        for file, label in histogram_files:
            worksheet.write(row, col, label)
            worksheet.insert_image(
                row + 1, col, file,
                {'x_scale': 0.7, 'y_scale': 0.7}
            )
            row += 20

    print(
        "\n✅ Excel file saved with results and embedded histograms: "
        "'bank-full_1000Repeats_GridSearch_Parallel.xlsx'"
    )

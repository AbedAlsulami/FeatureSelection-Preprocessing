if __name__ == "__main__":

    # heart_disease_gini_info_gain_top10_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    from numpy import mean
    import xlsxwriter

    # --- Load Data ---
    data = pd.read_csv('heart_disease.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['target']

    print("Target labels:", y_raw.unique())


    # --- Gini-based Feature Selection ---
    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        y = np.array(y)
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0.0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / counts.sum()) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        """Rank features by Gini gain, return top_k as DataFrame + indices."""
        y = np.array(y)
        gains = []
        for feature_index in range(X.shape[1]):
            gain = gini_gain(X, y, feature_index)
            gains.append((feature_index, gain))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f'Feature_{idx}' for idx in top_features]
        return pd.DataFrame(X_selected, columns=col_names), top_features


    # --- Utilities ---
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()
        if not X_numeric.empty:
            imputer = SimpleImputer(strategy='mean')
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)
        return X_numeric


    def calculate_specificity(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            return tn / (tn + fp) if (tn + fp) != 0 else 0.0
        else:
            return 0.0


    # --- Nested CV Settings ---
    repeats = 100  # ⚡ set to 1000 for full run
    outer_folds = 10
    inner_folds = 10

    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=repeat)

        outer_acc, outer_sens, outer_spec, outer_f1, outer_auc = [], [], [], [], []
        all_inner_means = []
        best_features_votes = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # --- Inner CV: rank features via Gini gain ---
            feature_votes = []
            inner_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                _, top_features = rank_gini_gain(X_train_inner_np, y_train_inner, top_k=10)
                feature_votes.extend(top_features)

                X_val_inner_np = X_val_inner.to_numpy()
                X_train_inner_sel = pd.DataFrame(
                    X_train_inner_np[:, top_features],
                    columns=[f'Feature_{idx}' for idx in top_features]
                )
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_features],
                    columns=[f'Feature_{idx}' for idx in top_features]
                )

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_inner.predict(X_val_inner_sel)
                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner_acc = mean(inner_acc)
            all_inner_means.append(mean_inner_acc)

            # --- Majority vote for top 10 features for this outer fold ---
            feature_counts = np.bincount(feature_votes)
            top_feature_indices = np.argsort(feature_counts)[::-1][:10]
            best_features_votes.extend(top_feature_indices)

            # --- Outer evaluation with selected top features ---
            X_train_outer_num = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_num = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_outer_final = pd.DataFrame(
                X_train_outer_num[:, top_feature_indices],
                columns=[f'Feature_{idx}' for idx in top_feature_indices]
            )
            X_val_outer_final = pd.DataFrame(
                X_val_outer_num[:, top_feature_indices],
                columns=[f'Feature_{idx}' for idx in top_feature_indices]
            )

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_final, y_train_outer)
            y_pred_outer = model_outer.predict(X_val_outer_final)

            # class index 1 for positive prob in binary {0,1}
            y_prob_outer = model_outer.predict_proba(X_val_outer_final)[:, 1]

            acc = accuracy_score(y_val_outer, y_pred_outer)
            sens = recall_score(y_val_outer, y_pred_outer, zero_division=0)
            spec = calculate_specificity(y_val_outer, y_pred_outer)
            f1s = f1_score(y_val_outer, y_pred_outer, zero_division=0)
            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer)
            auc_score = auc(fpr, tpr)

            outer_acc.append(acc)
            outer_sens.append(sens)
            outer_spec.append(spec)
            outer_f1.append(f1s)
            outer_auc.append(auc_score)

        # --- Store metrics per repeat ---
        results.append({
            'Repeat': repeat + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # --- Save all results + histograms ---
    results_df = pd.DataFrame(results)
    excel_file = 'heart_disease_gini_info_gain_top10_nestedCV_innerAcc.xlsx'

    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1 Score',
        'Outer CV AUC'
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric].dropna(), bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()
        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(metric[:25] + '_Hist')
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All runs complete! Nested CV with Gini gain (top 10 features) saved to {excel_file}')

    # Breast_Cancer_gini_info_gain_top10_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    from numpy import mean
    import xlsxwriter

    # --- Load Data ---
    data = pd.read_csv('Breast_Cancer.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['Status']

    print("Target labels:", y_raw.unique())  # e.g. ['Alive' 'Dead']

    POS_LABEL = 'Alive'  # positive class for Sensitivity/F1/ROC


    # --- Gini-based Feature Ranking ---
    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        y = np.array(y)
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0.0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / counts.sum()) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        """Rank features by Gini gain and return top_k as DataFrame + indices."""
        y = np.array(y)
        gains = []
        for feature_index in range(X.shape[1]):
            gain = gini_gain(X, y, feature_index)
            gains.append((feature_index, gain))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f'Feature_{idx}' for idx in top_features]
        return pd.DataFrame(X_selected, columns=col_names), top_features


    # --- Utilities ---
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()
        if not X_numeric.empty:
            imputer = SimpleImputer(strategy='mean')
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)
        return X_numeric


    def calculate_specificity(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
        else:
            specificity = 0
        return specificity


    # --- Nested CV Settings ---
    repeats = 100  # ⚡ set to 1000 for full run
    outer_folds = 10
    inner_folds = 10

    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=repeat)

        outer_acc, outer_sens, outer_spec, outer_f1, outer_auc = [], [], [], [], []
        all_inner_means = []

        best_features_votes = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # --- Inner CV: rank features via Gini gain ---
            feature_votes = []
            inner_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                _, top_features = rank_gini_gain(X_train_inner_np, y_train_inner, top_k=10)
                feature_votes.extend(top_features)

                X_val_inner_np = X_val_inner.to_numpy()
                X_train_inner_sel = pd.DataFrame(
                    X_train_inner_np[:, top_features],
                    columns=[f'Feature_{idx}' for idx in top_features]
                )
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_features],
                    columns=[f'Feature_{idx}' for idx in top_features]
                )

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_inner.predict(X_val_inner_sel)
                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner_acc = mean(inner_acc)
            all_inner_means.append(mean_inner_acc)

            # --- Majority vote for top 10 features in this outer fold ---
            feature_counts = np.bincount(feature_votes)
            top_feature_indices = np.argsort(feature_counts)[::-1][:10]
            best_features_votes.extend(top_feature_indices)

            # --- Outer evaluation using selected features ---
            X_train_outer_num = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_num = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_outer_final = pd.DataFrame(
                X_train_outer_num[:, top_feature_indices],
                columns=[f'Feature_{idx}' for idx in top_feature_indices]
            )
            X_val_outer_final = pd.DataFrame(
                X_val_outer_num[:, top_feature_indices],
                columns=[f'Feature_{idx}' for idx in top_feature_indices]
            )

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_final, y_train_outer)
            y_pred_outer = model_outer.predict(X_val_outer_final)

            # Safe probability index for positive class 'Alive'
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_final)[:, pos_idx]

            acc = accuracy_score(y_val_outer, y_pred_outer)
            sens = recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0)
            spec = calculate_specificity(y_val_outer, y_pred_outer)
            f1s = f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0)
            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            auc_score = auc(fpr, tpr)

            outer_acc.append(acc)
            outer_sens.append(sens)
            outer_spec.append(spec)
            outer_f1.append(f1s)
            outer_auc.append(auc_score)

        # --- Store metrics for this repeat ---
        results.append({
            'Repeat': repeat + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # --- Save all results + histograms ---
    results_df = pd.DataFrame(results)
    excel_file = 'Breast_Cancer_gini_info_gain_top10_nestedCV_innerAcc.xlsx'

    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1 Score',
        'Outer CV AUC'
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric].dropna(), bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()
        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(metric[:25] + '_Hist')
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All runs complete! Gini-gain top-10 with nested CV saved to {excel_file}')

    # survey_lung_cancer_gini_info_gain_top10_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score,
        recall_score,
        f1_score,
        roc_curve,
        auc,
        confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    from numpy import mean
    import xlsxwriter

    # --- Load Data ---
    data = pd.read_csv('survey lung cancer.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['LUNG_CANCER']

    print("Unique labels:", y_raw.unique())  # e.g. ['YES' 'NO']

    # Positive label: lung cancer present
    POS_LABEL = 'YES'


    # --- Gini-based Feature Ranking ---
    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        y = np.array(y)
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0.0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / counts.sum()) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        """Rank features by Gini gain and return top_k as DataFrame + indices."""
        y = np.array(y)
        gains = []
        for feature_index in range(X.shape[1]):
            gain = gini_gain(X, y, feature_index)
            gains.append((feature_index, gain))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f'Feature_{idx}' for idx in top_features]
        return pd.DataFrame(X_selected, columns=col_names), top_features


    # --- Utilities ---
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()
        if not X_numeric.empty:
            imputer = SimpleImputer(strategy='mean')
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)
        return X_numeric


    def calculate_specificity(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
        else:
            specificity = 0
        return specificity


    # --- Nested CV Settings ---
    repeats = 100  # ⚡ full run
    outer_folds = 10
    inner_folds = 10

    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=repeat)

        outer_acc, outer_sens, outer_spec, outer_f1, outer_auc = [], [], [], [], []
        all_inner_means = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # --- Inner CV: rank features via Gini gain ---
            feature_votes = []
            inner_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                _, top_features = rank_gini_gain(X_train_inner_np, y_train_inner, top_k=10)
                feature_votes.extend(top_features)

                X_val_inner_np = X_val_inner.to_numpy()
                X_train_inner_sel = pd.DataFrame(
                    X_train_inner_np[:, top_features],
                    columns=[f'Feature_{idx}' for idx in top_features]
                )
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_features],
                    columns=[f'Feature_{idx}' for idx in top_features]
                )

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_inner.predict(X_val_inner_sel)
                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner_acc = mean(inner_acc)
            all_inner_means.append(mean_inner_acc)

            # --- Majority vote for top 10 features in this outer fold ---
            feature_counts = np.bincount(feature_votes)
            top_feature_indices = np.argsort(feature_counts)[::-1][:10]

            # --- Outer evaluation using selected features ---
            X_train_outer_num = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_num = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_outer_final = pd.DataFrame(
                X_train_outer_num[:, top_feature_indices],
                columns=[f'Feature_{idx}' for idx in top_feature_indices]
            )
            X_val_outer_final = pd.DataFrame(
                X_val_outer_num[:, top_feature_indices],
                columns=[f'Feature_{idx}' for idx in top_feature_indices]
            )

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_final, y_train_outer)
            y_pred_outer = model_outer.predict(X_val_outer_final)

            # Safe probability index for positive class 'YES'
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_final)[:, pos_idx]

            acc = accuracy_score(y_val_outer, y_pred_outer)
            sens = recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0)
            spec = calculate_specificity(y_val_outer, y_pred_outer)
            f1s = f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0)
            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            auc_score = auc(fpr, tpr)

            outer_acc.append(acc)
            outer_sens.append(sens)
            outer_spec.append(spec)
            outer_f1.append(f1s)
            outer_auc.append(auc_score)

        # --- Store metrics for this repeat ---
        results.append({
            'Repeat': repeat + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # --- Save all results + histograms ---
    results_df = pd.DataFrame(results)
    excel_file = 'survey lung cancer_gini_info_gain_top10_1000x.xlsx'

    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    metrics = [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1 Score',
        'Outer CV AUC'
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric].dropna(), bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()
        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(metric[:25] + '_Hist')
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All runs complete! Gini-gain top-10 with nested CV saved to {excel_file}')

    # WA_Fn-UseC_-Telco-Customer-Churn_gini_info_gain_top10_1000x_with_inner_accuracy.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score, recall_score, f1_score,
        roc_curve, auc, confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    import xlsxwriter
    from numpy import mean

    # ===================================
    # Load Data
    # ===================================

    data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

    X_raw = data.iloc[:, :-1]
    y_raw = data["Churn"]

    print("Labels:", y_raw.unique())

    POS_LABEL = "Yes"  # Telco churn positive class
    assert POS_LABEL in y_raw.unique(), "Positive label not found!"


    # ===================================
    # Gini Feature Importance
    # ===================================

    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / sum(counts)) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        y = np.array(y)
        gains = []
        for idx in range(X.shape[1]):
            gains.append((idx, gini_gain(X, y, idx)))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        return top_features


    # ===================================
    # Utility Functions
    # ===================================

    def handle_missing_values(X):
        num_cols = X.select_dtypes(include=[np.number]).columns
        X_num = X[num_cols].copy()
        if not X_num.empty:
            imp = SimpleImputer(strategy="mean")
            X_num = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols)
        return X_num


    def calculate_specificity(y_true, y_pred):
        neg = [lab for lab in y_raw.unique() if lab != POS_LABEL][0]
        cm = confusion_matrix(y_true, y_pred, labels=[neg, POS_LABEL])
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) != 0 else 0


    # ===================================
    # Nested CV
    # ===================================

    repeats = 100  # 🔁 set to 1000 for full experiment
    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []

        inner_acc_means = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------
            # INNER CV: Select Features
            # -----------------------
            feature_votes = []
            inner_fold_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()

                # Rank features by Gini gain and take top 10
                top_features = rank_gini_gain(X_train_inner_np, y_train_inner)
                feature_votes.extend(top_features)

                X_train_inner_sel = X_train_inner.iloc[:, top_features]
                X_val_inner_sel = X_val_inner.iloc[:, top_features]

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)

                y_inner_pred = model_inner.predict(X_val_inner_sel)
                inner_fold_acc.append(accuracy_score(y_val_inner, y_inner_pred))

            # mean inner CV accuracy for this outer fold
            inner_acc_means.append(mean(inner_fold_acc))

            # -----------------------
            # OUTER CV Evaluation
            # -----------------------
            final_top10 = np.argsort(np.bincount(feature_votes))[::-1][:10]

            X_train_outer = handle_missing_values(X_train_outer_raw)
            X_val_outer = handle_missing_values(X_val_outer_raw)

            X_train_outer_sel = X_train_outer.iloc[:, final_top10]
            X_val_outer_sel = X_val_outer.iloc[:, final_top10]

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_sel, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_sel)
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_sel)[:, pos_idx]

            outer_acc_list.append(accuracy_score(y_val_outer, y_pred_outer))
            outer_sens_list.append(recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))
            outer_spec_list.append(calculate_specificity(y_val_outer, y_pred_outer))
            outer_f1_list.append(f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))

            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            outer_auc_list.append(auc(fpr, tpr))

        # store per-repeat results
        results.append({
            "Repeat": repeat + 1,
            "Mean Inner Accuracy": mean(inner_acc_means),
            "CV Accuracy": mean(outer_acc_list),
            "CV Sensitivity": mean(outer_sens_list),
            "CV Specificity": mean(outer_spec_list),
            "CV F1 Score": mean(outer_f1_list),
            "CV AUC": mean(outer_auc_list),
        })

    # ===================================
    # Save Results + Histograms
    # ===================================

    results_df = pd.DataFrame(results)

    writer = pd.ExcelWriter(
        "WA_Fn-UseC_-Telco-Customer-Churn_gini_info_gain_top10_1000x.xlsx",
        engine="xlsxwriter"
    )
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "CV Accuracy",
        "CV Sensitivity",
        "CV Specificity",
        "CV F1 Score",
        "CV AUC",
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()
        img = f"{metric}_hist.png"
        plt.savefig(img)
        plt.close()

        sheet = workbook.add_worksheet(metric.replace(" ", "_")[:25])
        sheet.insert_image("B2", img)

    writer.close()

    print("✅ Completed! Saved to WA_Fn-UseC_-Telco-Customer-Churn_gini_info_gain_top10_1000x.xlsx")

    # spambase_gini_info_gain_top10_1000x_with_inner_accuracy.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score, recall_score, f1_score,
        roc_curve, auc, confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    import xlsxwriter
    from numpy import mean

    # ===================================
    # Load Data
    # ===================================

    data = pd.read_csv("spambase.csv")

    X_raw = data.iloc[:, :-1]
    y_raw = data["spam"]

    print("Labels:", y_raw.unique())

    POS_LABEL = 1  # spam = positive class
    assert POS_LABEL in y_raw.unique(), "Positive label not found!"


    # ===================================
    # Gini Feature Importance
    # ===================================

    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / sum(counts)) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        y = np.array(y)
        gains = []
        for idx in range(X.shape[1]):
            gains.append((idx, gini_gain(X, y, idx)))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        return top_features


    # ===================================
    # Utility Functions
    # ===================================

    def handle_missing_values(X):
        num_cols = X.select_dtypes(include=[np.number]).columns
        X_num = X[num_cols].copy()
        if not X_num.empty:
            imp = SimpleImputer(strategy="mean")
            X_num = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols)
        return X_num


    def calculate_specificity(y_true, y_pred):
        neg = [lab for lab in y_raw.unique() if lab != POS_LABEL][0]
        cm = confusion_matrix(y_true, y_pred, labels=[neg, POS_LABEL])
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) != 0 else 0


    # ===================================
    # Nested CV
    # ===================================

    repeats = 100  # 🔁 set to 1000 for full experiment
    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []

        inner_acc_means = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------
            # INNER CV: Select Features
            # -----------------------
            feature_votes = []
            inner_fold_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()

                # Rank features by Gini gain and take top 10
                top_features = rank_gini_gain(X_train_inner_np, y_train_inner)
                feature_votes.extend(top_features)

                X_train_inner_sel = X_train_inner.iloc[:, top_features]
                X_val_inner_sel = X_val_inner.iloc[:, top_features]

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)

                y_inner_pred = model_inner.predict(X_val_inner_sel)
                inner_fold_acc.append(accuracy_score(y_val_inner, y_inner_pred))

            # mean inner CV accuracy for this outer fold
            inner_acc_means.append(mean(inner_fold_acc))

            # -----------------------
            # OUTER CV Evaluation
            # -----------------------
            final_top10 = np.argsort(np.bincount(feature_votes))[::-1][:10]

            X_train_outer = handle_missing_values(X_train_outer_raw)
            X_val_outer = handle_missing_values(X_val_outer_raw)

            X_train_outer_sel = X_train_outer.iloc[:, final_top10]
            X_val_outer_sel = X_val_outer.iloc[:, final_top10]

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_sel, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_sel)
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_sel)[:, pos_idx]

            outer_acc_list.append(accuracy_score(y_val_outer, y_pred_outer))
            outer_sens_list.append(recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))
            outer_spec_list.append(calculate_specificity(y_val_outer, y_pred_outer))
            outer_f1_list.append(f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))

            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            outer_auc_list.append(auc(fpr, tpr))

        # store per-repeat results
        results.append({
            "Repeat": repeat + 1,
            "Mean Inner Accuracy": mean(inner_acc_means),
            "CV Accuracy": mean(outer_acc_list),
            "CV Sensitivity": mean(outer_sens_list),
            "CV Specificity": mean(outer_spec_list),
            "CV F1 Score": mean(outer_f1_list),
            "CV AUC": mean(outer_auc_list),
        })

    # ===================================
    # Save Results + Histograms
    # ===================================

    results_df = pd.DataFrame(results)

    writer = pd.ExcelWriter("spambase_gini_info_gain_top10_1000x.xlsx", engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "CV Accuracy",
        "CV Sensitivity",
        "CV Specificity",
        "CV F1 Score",
        "CV AUC",
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()
        img = f"{metric}_hist.png"
        plt.savefig(img)
        plt.close()

        sheet = workbook.add_worksheet(metric.replace(" ", "_")[:25])
        sheet.insert_image("B2", img)

    writer.close()

    print("✅ Completed! Saved to spambase_gini_info_gain_top10_1000x.xlsx")

    # TUANDROMD_gini_info_gain_top10_1000x_with_inner_accuracy.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score, recall_score, f1_score,
        roc_curve, auc, confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    import xlsxwriter
    from numpy import mean

    # ===================================
    # Load Data
    # ===================================

    data = pd.read_csv("TUANDROMD.csv")

    X_raw = data.iloc[:, :-1]
    y_raw = data["Label"]

    print("Labels:", y_raw.unique())

    POS_LABEL = 1  # positive class
    assert POS_LABEL in y_raw.unique(), "Positive label not found!"


    # ===================================
    # Gini Feature Importance
    # ===================================

    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / sum(counts)) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        y = np.array(y)
        gains = []
        for idx in range(X.shape[1]):
            gains.append((idx, gini_gain(X, y, idx)))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        return top_features


    # ===================================
    # Utility Functions
    # ===================================

    def handle_missing_values(X):
        num_cols = X.select_dtypes(include=[np.number]).columns
        X_num = X[num_cols].copy()
        if not X_num.empty:
            imp = SimpleImputer(strategy="mean")
            X_num = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols)
        return X_num


    def calculate_specificity(y_true, y_pred):
        neg = [lab for lab in y_raw.unique() if lab != POS_LABEL][0]
        cm = confusion_matrix(y_true, y_pred, labels=[neg, POS_LABEL])
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) != 0 else 0


    # ===================================
    # Nested CV
    # ===================================

    repeats = 100  # 🔁 set to 1000 for full experiment
    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []

        inner_acc_means = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------
            # INNER CV: Select Features
            # -----------------------
            feature_votes = []
            inner_fold_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()

                # Rank features by Gini gain and take top 10
                top_features = rank_gini_gain(X_train_inner_np, y_train_inner)
                feature_votes.extend(top_features)

                X_train_inner_sel = X_train_inner.iloc[:, top_features]
                X_val_inner_sel = X_val_inner.iloc[:, top_features]

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)

                y_inner_pred = model_inner.predict(X_val_inner_sel)
                inner_fold_acc.append(accuracy_score(y_val_inner, y_inner_pred))

            # mean inner CV accuracy for this outer fold
            inner_acc_means.append(mean(inner_fold_acc))

            # -----------------------
            # OUTER CV Evaluation
            # -----------------------
            final_top10 = np.argsort(np.bincount(feature_votes))[::-1][:10]

            X_train_outer = handle_missing_values(X_train_outer_raw)
            X_val_outer = handle_missing_values(X_val_outer_raw)

            X_train_outer_sel = X_train_outer.iloc[:, final_top10]
            X_val_outer_sel = X_val_outer.iloc[:, final_top10]

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_sel, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_sel)
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_sel)[:, pos_idx]

            outer_acc_list.append(accuracy_score(y_val_outer, y_pred_outer))
            outer_sens_list.append(recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))
            outer_spec_list.append(calculate_specificity(y_val_outer, y_pred_outer))
            outer_f1_list.append(f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))

            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            outer_auc_list.append(auc(fpr, tpr))

        # store per-repeat results
        results.append({
            "Repeat": repeat + 1,
            "Mean Inner Accuracy": mean(inner_acc_means),
            "CV Accuracy": mean(outer_acc_list),
            "CV Sensitivity": mean(outer_sens_list),
            "CV Specificity": mean(outer_spec_list),
            "CV F1 Score": mean(outer_f1_list),
            "CV AUC": mean(outer_auc_list),
        })

    # ===================================
    # Save Results + Histograms
    # ===================================

    results_df = pd.DataFrame(results)

    writer = pd.ExcelWriter("TUANDROMD_gini_info_gain_top10_1000x.xlsx", engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "CV Accuracy",
        "CV Sensitivity",
        "CV Specificity",
        "CV F1 Score",
        "CV AUC",
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()
        img = f"{metric}_hist.png"
        plt.savefig(img)
        plt.close()

        sheet = workbook.add_worksheet(metric.replace(" ", "_")[:25])
        sheet.insert_image("B2", img)

    writer.close()

    print("✅ Completed! Saved to TUANDROMD_gini_info_gain_top10_1000x.xlsx")

    # Bank_Personal_Loan_Modelling_gini_info_gain_top10_1000x_with_inner_accuracy.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score, recall_score, f1_score,
        roc_curve, auc, confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    import xlsxwriter
    from numpy import mean

    # ===================================
    # Load Data
    # ===================================

    data = pd.read_csv("Bank_Personal_Loan_Modelling.csv")

    X_raw = data.iloc[:, :-1]
    y_raw = data["Personal Loan"]

    print("Labels:", y_raw.unique())

    POS_LABEL = 1  # positive class = took personal loan
    assert POS_LABEL in y_raw.unique(), "Positive label not found!"


    # ===================================
    # Gini Feature Importance
    # ===================================

    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / sum(counts)) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        y = np.array(y)
        gains = []
        for idx in range(X.shape[1]):
            gains.append((idx, gini_gain(X, y, idx)))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        return top_features


    # ===================================
    # Utility Functions
    # ===================================

    def handle_missing_values(X):
        num_cols = X.select_dtypes(include=[np.number]).columns
        X_num = X[num_cols].copy()
        if not X_num.empty:
            imp = SimpleImputer(strategy="mean")
            X_num = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols)
            # Shift all values to be non-negative (MultinomialNB requirement)
            X_num = X_num - X_num.min().min()
        return X_num


    def calculate_specificity(y_true, y_pred):
        neg = [lab for lab in y_raw.unique() if lab != POS_LABEL][0]
        cm = confusion_matrix(y_true, y_pred, labels=[neg, POS_LABEL])
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) != 0 else 0


    # ===================================
    # Nested CV
    # ===================================

    repeats = 100  # 🔁 set to 1000 for full experiment
    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []

        inner_acc_means = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------
            # INNER CV: Select Features
            # -----------------------
            feature_votes = []
            inner_fold_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()

                # Rank features by Gini gain and take top 10
                top_features = rank_gini_gain(X_train_inner_np, y_train_inner)
                feature_votes.extend(top_features)

                X_train_inner_sel = X_train_inner.iloc[:, top_features]
                X_val_inner_sel = X_val_inner.iloc[:, top_features]

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)

                y_inner_pred = model_inner.predict(X_val_inner_sel)
                inner_fold_acc.append(accuracy_score(y_val_inner, y_inner_pred))

            # mean inner CV accuracy for this outer fold
            inner_acc_means.append(mean(inner_fold_acc))

            # -----------------------
            # OUTER CV Evaluation
            # -----------------------
            final_top10 = np.argsort(np.bincount(feature_votes))[::-1][:10]

            X_train_outer = handle_missing_values(X_train_outer_raw)
            X_val_outer = handle_missing_values(X_val_outer_raw)

            X_train_outer_sel = X_train_outer.iloc[:, final_top10]
            X_val_outer_sel = X_val_outer.iloc[:, final_top10]

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_sel, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_sel)
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_sel)[:, pos_idx]

            outer_acc_list.append(accuracy_score(y_val_outer, y_pred_outer))
            outer_sens_list.append(recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))
            outer_spec_list.append(calculate_specificity(y_val_outer, y_pred_outer))
            outer_f1_list.append(f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))

            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            outer_auc_list.append(auc(fpr, tpr))

        # store per-repeat results
        results.append({
            "Repeat": repeat + 1,
            "Mean Inner Accuracy": mean(inner_acc_means),
            "CV Accuracy": mean(outer_acc_list),
            "CV Sensitivity": mean(outer_sens_list),
            "CV Specificity": mean(outer_spec_list),
            "CV F1 Score": mean(outer_f1_list),
            "CV AUC": mean(outer_auc_list),
        })

    # ===================================
    # Save Results + Histograms
    # ===================================

    results_df = pd.DataFrame(results)

    writer = pd.ExcelWriter("Bank_Personal_Loan_Modelling_gini_info_gain_top10_1000x.xlsx", engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "CV Accuracy",
        "CV Sensitivity",
        "CV Specificity",
        "CV F1 Score",
        "CV AUC",
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()
        img = f"{metric}_hist.png"
        plt.savefig(img)
        plt.close()

        # Excel sheet names have a length limit, so truncate
        sheet = workbook.add_worksheet(metric.replace(" ", "_")[:25])
        sheet.insert_image("B2", img)

    writer.close()

    print("✅ Completed! Saved to Bank_Personal_Loan_Modelling_gini_info_gain_top10_1000x.xlsx")



    # risk_factors_cervical_cancer_gini_info_gain_top10_1000x_with_inner_accuracy.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score, recall_score, f1_score,
        roc_curve, auc, confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    import xlsxwriter
    from numpy import mean

    # ===================================
    # Load Data
    # ===================================

    data = pd.read_csv("risk_factors_cervical_cancer.csv")

    X_raw = data.iloc[:, :-1]
    y_raw = data["Biopsy"]

    print("Labels:", y_raw.unique())

    POS_LABEL = 1  # positive class
    assert POS_LABEL in y_raw.unique(), "Positive label not found!"


    # ===================================
    # Gini Feature Importance
    # ===================================

    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / sum(counts)) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        y = np.array(y)
        gains = []
        for idx in range(X.shape[1]):
            gains.append((idx, gini_gain(X, y, idx)))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        return top_features


    # ===================================
    # Utility Functions
    # ===================================

    def handle_missing_values(X):
        num_cols = X.select_dtypes(include=[np.number]).columns
        X_num = X[num_cols].copy()
        if not X_num.empty:
            imp = SimpleImputer(strategy="mean")
            X_num = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols)
            # Shift all values to be non-negative for MultinomialNB
            X_num = X_num - X_num.min().min()
        return X_num


    def calculate_specificity(y_true, y_pred):
        neg = [lab for lab in y_raw.unique() if lab != POS_LABEL][0]
        cm = confusion_matrix(y_true, y_pred, labels=[neg, POS_LABEL])
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) != 0 else 0


    # ===================================
    # Nested CV
    # ===================================

    repeats = 100  # 🔁 set to 1000 for full experiment
    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []

        inner_acc_means = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------
            # INNER CV: Select Features
            # -----------------------
            feature_votes = []
            inner_fold_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()

                # Rank features by Gini gain and take top 10
                top_features = rank_gini_gain(X_train_inner_np, y_train_inner)
                feature_votes.extend(top_features)

                X_train_inner_sel = X_train_inner.iloc[:, top_features]
                X_val_inner_sel = X_val_inner.iloc[:, top_features]

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)

                y_inner_pred = model_inner.predict(X_val_inner_sel)
                inner_fold_acc.append(accuracy_score(y_val_inner, y_inner_pred))

            # mean inner CV accuracy for this outer fold
            inner_acc_means.append(mean(inner_fold_acc))

            # -----------------------
            # OUTER CV Evaluation
            # -----------------------
            final_top10 = np.argsort(np.bincount(feature_votes))[::-1][:10]

            X_train_outer = handle_missing_values(X_train_outer_raw)
            X_val_outer = handle_missing_values(X_val_outer_raw)

            X_train_outer_sel = X_train_outer.iloc[:, final_top10]
            X_val_outer_sel = X_val_outer.iloc[:, final_top10]

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_sel, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_sel)
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_sel)[:, pos_idx]

            outer_acc_list.append(accuracy_score(y_val_outer, y_pred_outer))
            outer_sens_list.append(recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))
            outer_spec_list.append(calculate_specificity(y_val_outer, y_pred_outer))
            outer_f1_list.append(f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))

            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            outer_auc_list.append(auc(fpr, tpr))

        # store per-repeat results
        results.append({
            "Repeat": repeat + 1,
            "Mean Inner Accuracy": mean(inner_acc_means),
            "CV Accuracy": mean(outer_acc_list),
            "CV Sensitivity": mean(outer_sens_list),
            "CV Specificity": mean(outer_spec_list),
            "CV F1 Score": mean(outer_f1_list),
            "CV AUC": mean(outer_auc_list),
        })

    # ===================================
    # Save Results + Histograms
    # ===================================

    results_df = pd.DataFrame(results)

    writer = pd.ExcelWriter("risk_factors_cervical_cancer_gini_info_gain_top10_1000x.xlsx", engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "CV Accuracy",
        "CV Sensitivity",
        "CV Specificity",
        "CV F1 Score",
        "CV AUC",
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()
        img = f"{metric}_hist.png"
        plt.savefig(img)
        plt.close()

        sheet = workbook.add_worksheet(metric.replace(" ", "_")[:25])
        sheet.insert_image("B2", img)

    writer.close()

    print("✅ Completed! Saved to risk_factors_cervical_cancer_gini_info_gain_top10_1000x.xlsx")



    # DIA_trainingset_RDKit_descriptors_gini_info_gain_top10_1000x_with_inner_accuracy.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score, recall_score, f1_score,
        roc_curve, auc, confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    import xlsxwriter
    from numpy import mean

    # ===================================
    # Load Data
    # ===================================

    data = pd.read_csv("DIA_trainingset_RDKit_descriptors.csv")

    X_raw = data.iloc[:, :-1]
    y_raw = data["Label"]

    print("Labels:", y_raw.unique())

    POS_LABEL = 1  # positive class
    assert POS_LABEL in y_raw.unique(), "Positive label not found!"


    # ===================================
    # Gini Feature Importance
    # ===================================

    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / sum(counts)) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        y = np.array(y)
        gains = []
        for idx in range(X.shape[1]):
            gains.append((idx, gini_gain(X, y, idx)))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        return top_features


    # ===================================
    # Utility Functions
    # ===================================

    def handle_missing_values(X):
        num_cols = X.select_dtypes(include=[np.number]).columns
        X_num = X[num_cols].copy()
        if not X_num.empty:
            imp = SimpleImputer(strategy="mean")
            X_num = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols)
            # Shift all values to be non-negative for MultinomialNB
            X_num = X_num - X_num.min().min()
        return X_num


    def calculate_specificity(y_true, y_pred):
        neg = [lab for lab in y_raw.unique() if lab != POS_LABEL][0]
        cm = confusion_matrix(y_true, y_pred, labels=[neg, POS_LABEL])
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) != 0 else 0


    # ===================================
    # Nested CV
    # ===================================

    repeats = 100  # 🔁 set to 1000 for full experiment
    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []

        inner_acc_means = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------
            # INNER CV: Select Features
            # -----------------------
            feature_votes = []
            inner_fold_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()

                # Rank features by Gini gain and take top 10
                top_features = rank_gini_gain(X_train_inner_np, y_train_inner)
                feature_votes.extend(top_features)

                X_train_inner_sel = X_train_inner.iloc[:, top_features]
                X_val_inner_sel = X_val_inner.iloc[:, top_features]

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)

                y_inner_pred = model_inner.predict(X_val_inner_sel)
                inner_fold_acc.append(accuracy_score(y_val_inner, y_inner_pred))

            # mean inner CV accuracy for this outer fold
            inner_acc_means.append(mean(inner_fold_acc))

            # -----------------------
            # OUTER CV Evaluation
            # -----------------------
            final_top10 = np.argsort(np.bincount(feature_votes))[::-1][:10]

            X_train_outer = handle_missing_values(X_train_outer_raw)
            X_val_outer = handle_missing_values(X_val_outer_raw)

            X_train_outer_sel = X_train_outer.iloc[:, final_top10]
            X_val_outer_sel = X_val_outer.iloc[:, final_top10]

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_sel, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_sel)
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_sel)[:, pos_idx]

            outer_acc_list.append(accuracy_score(y_val_outer, y_pred_outer))
            outer_sens_list.append(recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))
            outer_spec_list.append(calculate_specificity(y_val_outer, y_pred_outer))
            outer_f1_list.append(f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))

            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            outer_auc_list.append(auc(fpr, tpr))

        # store per-repeat results
        results.append({
            "Repeat": repeat + 1,
            "Mean Inner Accuracy": mean(inner_acc_means),
            "CV Accuracy": mean(outer_acc_list),
            "CV Sensitivity": mean(outer_sens_list),
            "CV Specificity": mean(outer_spec_list),
            "CV F1 Score": mean(outer_f1_list),
            "CV AUC": mean(outer_auc_list),
        })

    # ===================================
    # Save Results + Histograms
    # ===================================

    results_df = pd.DataFrame(results)

    writer = pd.ExcelWriter("DIA_trainingset_RDKit_descriptors_gini_info_gain_top10_1000x.xlsx", engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "CV Accuracy",
        "CV Sensitivity",
        "CV Specificity",
        "CV F1 Score",
        "CV AUC",
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()
        img_path = f"{metric}_hist.png"
        plt.savefig(img_path)
        plt.close()

        # Excel sheet names are limited; truncate
        sheet = workbook.add_worksheet(metric.replace(" ", "_")[:25])
        sheet.insert_image("B2", img_path)

    writer.close()

    print("✅ Completed! Saved to DIA_trainingset_RDKit_descriptors_gini_info_gain_top10_1000x.xlsx")



    # bank-full_gini_info_gain_top10_1000x_with_inner_accuracy.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score, recall_score, f1_score,
        roc_curve, auc, confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    import xlsxwriter
    from numpy import mean

    # ===================================
    # Load Data
    # ===================================

    data = pd.read_csv("bank-full.csv")

    X_raw = data.iloc[:, :-1]
    y_raw = data["y"]

    print("Labels:", y_raw.unique())

    POS_LABEL = "yes"  # positive class for bank marketing
    assert POS_LABEL in y_raw.unique(), "Positive label not found!"


    # ===================================
    # Gini Feature Importance
    # ===================================

    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / sum(counts)) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        y = np.array(y)
        gains = []
        for idx in range(X.shape[1]):
            gains.append((idx, gini_gain(X, y, idx)))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        return top_features


    # ===================================
    # Utility Functions
    # ===================================

    def handle_missing_values(X):
        num_cols = X.select_dtypes(include=[np.number]).columns
        X_num = X[num_cols].copy()
        if not X_num.empty:
            imp = SimpleImputer(strategy="mean")
            X_num = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols)
            # Ensure non-negative for MultinomialNB
            X_num = X_num - X_num.min().min()
        return X_num


    def calculate_specificity(y_true, y_pred):
        neg = [label for label in y_raw.unique() if label != POS_LABEL][0]
        cm = confusion_matrix(y_true, y_pred, labels=[neg, POS_LABEL])
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) != 0 else 0


    # ===================================
    # Nested CV
    # ===================================

    repeats = 100  # 🔁 set to 1000 for full experiment
    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []

        inner_acc_means = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------
            # INNER CV: Select Features
            # -----------------------
            feature_votes = []
            inner_fold_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()

                # Rank features by Gini gain and take top 10
                top_features = rank_gini_gain(X_train_inner_np, y_train_inner)
                feature_votes.extend(top_features)

                X_train_inner_sel = X_train_inner.iloc[:, top_features]
                X_val_inner_sel = X_val_inner.iloc[:, top_features]

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)

                y_inner_pred = model_inner.predict(X_val_inner_sel)
                inner_fold_acc.append(accuracy_score(y_val_inner, y_inner_pred))

            # mean inner CV accuracy for this outer fold
            inner_acc_means.append(mean(inner_fold_acc))

            # -----------------------
            # OUTER CV Evaluation
            # -----------------------
            final_top10 = np.argsort(np.bincount(feature_votes))[::-1][:10]

            X_train_outer = handle_missing_values(X_train_outer_raw)
            X_val_outer = handle_missing_values(X_val_outer_raw)

            X_train_outer_sel = X_train_outer.iloc[:, final_top10]
            X_val_outer_sel = X_val_outer.iloc[:, final_top10]

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_sel, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_sel)
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_sel)[:, pos_idx]

            outer_acc_list.append(accuracy_score(y_val_outer, y_pred_outer))
            outer_sens_list.append(recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))
            outer_spec_list.append(calculate_specificity(y_val_outer, y_pred_outer))
            outer_f1_list.append(f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))

            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            outer_auc_list.append(auc(fpr, tpr))

        # store per-repeat results
        results.append({
            "Repeat": repeat + 1,
            "Mean Inner Accuracy": mean(inner_acc_means),
            "CV Accuracy": mean(outer_acc_list),
            "CV Sensitivity": mean(outer_sens_list),
            "CV Specificity": mean(outer_spec_list),
            "CV F1 Score": mean(outer_f1_list),
            "CV AUC": mean(outer_auc_list),
        })

    # ===================================
    # Save Results + Histograms
    # ===================================

    results_df = pd.DataFrame(results)

    writer = pd.ExcelWriter("bank-full_gini_info_gain_top10_1000x.xlsx", engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "CV Accuracy",
        "CV Sensitivity",
        "CV Specificity",
        "CV F1 Score",
        "CV AUC",
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()
        img_path = f"{metric}_hist.png"
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(metric.replace(" ", "_")[:25])
        worksheet.insert_image("B2", img_path)

    writer.close()

    print("✅ Completed! Saved to bank-full_gini_info_gain_top10_1000x.xlsx")

    # online_shoppers_intention_gini_info_gain_top10_1000x_with_inner_accuracy.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    import xlsxwriter
    from numpy import mean

    # ===================================
    # Load Data
    # ===================================
    data = pd.read_csv("online_shoppers_intention.csv")
    X_raw = data.iloc[:, :-1]
    y_raw = data["Revenue"]

    print("Labels:", y_raw.unique())

    POS_LABEL = True
    assert POS_LABEL in y_raw.unique(), "Positive label not found!"


    # ===================================
    # Gini Feature Importance
    # ===================================
    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / sum(counts)) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        y = np.array(y)
        gains = []
        for idx in range(X.shape[1]):
            gains.append((idx, gini_gain(X, y, idx)))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        return top_features


    # ===================================
    # Utility Functions
    # ===================================
    def handle_missing_values(X):
        num_cols = X.select_dtypes(include=[np.number]).columns
        X_num = X[num_cols].copy()
        if not X_num.empty:
            imp = SimpleImputer(strategy="mean")
            X_num = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols)
        return X_num


    def calculate_specificity(y_true, y_pred):
        neg = [lab for lab in y_raw.unique() if lab != POS_LABEL][0]
        cm = confusion_matrix(y_true, y_pred, labels=[neg, POS_LABEL])
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) != 0 else 0


    # ===================================
    # Nested CV
    # ===================================
    repeats = 100
    results = []

    for repeat in range(repeats):

        outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []
        inner_acc_means = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):

            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()
            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------
            # INNER CV: Select Features
            # -----------------------
            feature_votes = []
            inner_fold_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()
                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()

                top_features = rank_gini_gain(X_train_inner_np, y_train_inner)
                feature_votes.extend(top_features)

                X_train_inner_sel = X_train_inner.iloc[:, top_features]
                X_val_inner_sel = X_val_inner.iloc[:, top_features]

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)
                inner_fold_acc.append(accuracy_score(y_val_inner, model_inner.predict(X_val_inner_sel)))

            # mean inner CV accuracy for this outer fold
            inner_acc_means.append(mean(inner_fold_acc))

            # -----------------------
            # OUTER CV Evaluation
            # -----------------------
            final_top10 = np.argsort(np.bincount(feature_votes))[::-1][:10]

            X_train_outer = handle_missing_values(X_train_outer_raw)
            X_val_outer = handle_missing_values(X_val_outer_raw)

            X_train_outer_sel = X_train_outer.iloc[:, final_top10]
            X_val_outer_sel = X_val_outer.iloc[:, final_top10]

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_sel, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_sel)
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_sel)[:, pos_idx]

            outer_acc_list.append(accuracy_score(y_val_outer, y_pred_outer))
            outer_sens_list.append(recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))
            outer_spec_list.append(calculate_specificity(y_val_outer, y_pred_outer))
            outer_f1_list.append(f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))
            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            outer_auc_list.append(auc(fpr, tpr))

        # store per-repeat results
        results.append({
            "Repeat": repeat + 1,
            "Mean Inner Accuracy": mean(inner_acc_means),
            "CV Accuracy": mean(outer_acc_list),
            "CV Sensitivity": mean(outer_sens_list),
            "CV Specificity": mean(outer_spec_list),
            "CV F1 Score": mean(outer_f1_list),
            "CV AUC": mean(outer_auc_list)
        })

    # ===================================
    # Save Results + Histograms
    # ===================================
    results_df = pd.DataFrame(results)
    writer = pd.ExcelWriter("online_shoppers_intention_gini_info_gain_top10_1000x.xlsx", engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "CV Accuracy",
        "CV Sensitivity",
        "CV Specificity",
        "CV F1 Score",
        "CV AUC"
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()
        img = f"{metric}_hist.png"
        plt.savefig(img)
        plt.close()
        sheet = workbook.add_worksheet(metric.replace(" ", "_")[:25])
        sheet.insert_image("B2", img)

    writer.close()
    print("✅ Completed! Saved to online_shoppers_intention_gini_info_gain_top10_1000x.xlsx")

    # UCI_Credit_Card_gini_info_gain_top10_1000x_with_inner_accuracy.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import (
        accuracy_score, recall_score, f1_score,
        roc_curve, auc, confusion_matrix
    )
    from sklearn.impute import SimpleImputer
    import xlsxwriter
    from numpy import mean

    # ===================================
    # Load Data
    # ===================================

    data = pd.read_csv("UCI_Credit_Card.csv")

    X_raw = data.iloc[:, :-1]
    y_raw = data["default.payment.next.month"]

    print("Labels:", y_raw.unique())

    POS_LABEL = 1  # default = positive class
    assert POS_LABEL in y_raw.unique(), "Positive label not found!"


    # ===================================
    # Gini Feature Importance
    # ===================================

    def gini(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return 1 - np.sum(probabilities ** 2)


    def gini_gain(X, y, feature_index):
        total = gini(y)
        values, counts = np.unique(X[:, feature_index], return_counts=True)
        weighted = 0
        for i, v in enumerate(values):
            child_y = y[X[:, feature_index] == v]
            weighted += (counts[i] / sum(counts)) * gini(child_y)
        return total - weighted


    def rank_gini_gain(X, y, top_k=10):
        y = np.array(y)
        gains = []
        for idx in range(X.shape[1]):
            gains.append((idx, gini_gain(X, y, idx)))
        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        return top_features


    # ===================================
    # Utility Functions
    # ===================================

    def handle_missing_values(X):
        num_cols = X.select_dtypes(include=[np.number]).columns
        X_num = X[num_cols].copy()
        if not X_num.empty:
            imp = SimpleImputer(strategy="mean")
            X_num = pd.DataFrame(imp.fit_transform(X_num), columns=num_cols)
            # Ensure non-negative for MultinomialNB
            X_num = X_num - X_num.min().min()
        return X_num


    def calculate_specificity(y_true, y_pred):
        neg = [lab for lab in y_raw.unique() if lab != POS_LABEL][0]
        cm = confusion_matrix(y_true, y_pred, labels=[neg, POS_LABEL])
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) != 0 else 0


    # ===================================
    # Nested CV
    # ===================================

    repeats = 100  # 🔁 set to 1000 for full experiment
    results = []

    for repeat in range(repeats):
        outer_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)
        inner_cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []

        inner_acc_means = []

        for train_idx_outer, val_idx_outer in outer_cv.split(X_raw, y_raw):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------
            # INNER CV: Select Features
            # -----------------------
            feature_votes = []
            inner_fold_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()

                # Rank features by Gini gain and take top 10
                top_features = rank_gini_gain(X_train_inner_np, y_train_inner)
                feature_votes.extend(top_features)

                X_train_inner_sel = X_train_inner.iloc[:, top_features]
                X_val_inner_sel = X_val_inner.iloc[:, top_features]

                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_sel, y_train_inner)

                y_inner_pred = model_inner.predict(X_val_inner_sel)
                inner_fold_acc.append(accuracy_score(y_val_inner, y_inner_pred))

            # mean inner CV accuracy for this outer fold
            inner_acc_means.append(mean(inner_fold_acc))

            # -----------------------
            # OUTER CV Evaluation
            # -----------------------
            final_top10 = np.argsort(np.bincount(feature_votes))[::-1][:10]

            X_train_outer = handle_missing_values(X_train_outer_raw)
            X_val_outer = handle_missing_values(X_val_outer_raw)

            X_train_outer_sel = X_train_outer.iloc[:, final_top10]
            X_val_outer_sel = X_val_outer.iloc[:, final_top10]

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_sel, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_sel)
            pos_idx = list(model_outer.classes_).index(POS_LABEL)
            y_prob_outer = model_outer.predict_proba(X_val_outer_sel)[:, pos_idx]

            outer_acc_list.append(accuracy_score(y_val_outer, y_pred_outer))
            outer_sens_list.append(recall_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))
            outer_spec_list.append(calculate_specificity(y_val_outer, y_pred_outer))
            outer_f1_list.append(f1_score(y_val_outer, y_pred_outer, pos_label=POS_LABEL, zero_division=0))

            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label=POS_LABEL)
            outer_auc_list.append(auc(fpr, tpr))

        # store per-repeat results
        results.append({
            "Repeat": repeat + 1,
            "Mean Inner Accuracy": mean(inner_acc_means),
            "CV Accuracy": mean(outer_acc_list),
            "CV Sensitivity": mean(outer_sens_list),
            "CV Specificity": mean(outer_spec_list),
            "CV F1 Score": mean(outer_f1_list),
            "CV AUC": mean(outer_auc_list),
        })

    # ===================================
    # Save Results + Histograms
    # ===================================

    results_df = pd.DataFrame(results)

    writer = pd.ExcelWriter("UCI_Credit_Card_gini_info_gain_top10_1000x.xlsx", engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "CV Accuracy",
        "CV Sensitivity",
        "CV Specificity",
        "CV F1 Score",
        "CV AUC",
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric], bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()
        img_path = f"{metric}_hist.png"
        plt.savefig(img_path)
        plt.close()

        # Excel sheet names have a 31-char limit; truncate if needed
        sheet = workbook.add_worksheet(metric.replace(" ", "_")[:25])
        sheet.insert_image("B2", img_path)

    writer.close()

    print("✅ Completed! Saved to UCI_Credit_Card_gini_info_gain_top10_1000x.xlsx")

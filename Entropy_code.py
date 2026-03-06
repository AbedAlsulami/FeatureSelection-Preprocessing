if __name__ == "__main__":

    # heart_disease__entropy_info_gain_top10_nestedCV_innerAcc.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
    from sklearn.impute import SimpleImputer
    from numpy import mean
    import xlsxwriter

    # --- Load Data ---
    data = pd.read_csv('heart_disease.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['target']


    # --- Entropy-based Feature Selection ---
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return -np.sum(probabilities * np.log2(probabilities + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_entropy = entropy(y)

        unique_values, indices = np.unique(X[:, feature_index], return_inverse=True)
        weighted_entropy = 0.0

        for value in unique_values:
            value_idx = np.where(unique_values == value)[0][0]
            child_indices = np.where(indices == value_idx)[0]
            child_y = y[child_indices]
            weighted_entropy += (len(child_y) / len(y)) * entropy(child_y)

        return parent_entropy - weighted_entropy


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k columns
        - list of selected feature indices (relative to X columns)
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gain = information_gain(X, y, feature_index)
            gains.append((feature_index, gain))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f"Feature_{idx}" for idx in top_features]

        return pd.DataFrame(X_selected, columns=col_names), top_features


    # --- Utilities ---
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()

        if not X_numeric.empty:
            imputer = SimpleImputer(strategy="mean")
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


    # --- Nested CV settings ---
    repeats = 100  # ✅ set to 1000 for your full run
    outer_folds = 10
    inner_folds = 10

    results = []

    for repeat in range(repeats):
        print(f"\n=== Repeat {repeat} ===")

        outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []

        # to compute Mean Inner Accuracy across outer folds
        all_inner_fold_acc = []

        # optional: collect feature votes across outer folds (for later analysis if you want)
        all_feature_votes = []

        for fold_idx, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # --- Inner CV: feature selection via info gain ---
            inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=repeat)

            feature_votes = []
            inner_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                # preprocess (numeric + impute)
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_train_inner_np = X_train_inner.to_numpy()

                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # rank features on inner-train
                X_train_inner_selected, top_features = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
                feature_votes.extend(top_features)

                # build inner validation sets using same feature indices
                X_val_inner = handle_missing_values(X_val_inner_raw)
                X_val_inner_np = X_val_inner.to_numpy()
                X_val_inner_selected = pd.DataFrame(
                    X_val_inner_np[:, top_features],
                    columns=[f"Feature_{idx}" for idx in top_features]
                )

                # train & evaluate on inner fold
                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_selected, y_train_inner)

                y_val_inner_pred = model_inner.predict(X_val_inner_selected)
                acc_inner = accuracy_score(y_val_inner, y_val_inner_pred)
                inner_acc.append(acc_inner)

            # mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # majority vote for top 10 features from inner folds
            feature_counts = np.bincount(feature_votes)
            top_feature_indices = np.argsort(feature_counts)[::-1][:10]
            all_feature_votes.extend(top_feature_indices)

            # --- Outer evaluation using selected top 10 features ---
            # preprocess outer train/val
            X_train_outer_proc = handle_missing_values(X_train_outer_raw)
            X_train_outer_np = X_train_outer_proc.to_numpy()

            X_val_outer_proc = handle_missing_values(X_val_outer_raw)
            X_val_outer_np = X_val_outer_proc.to_numpy()

            X_train_outer_final = pd.DataFrame(
                X_train_outer_np[:, top_feature_indices],
                columns=[f"Feature_{idx}" for idx in top_feature_indices]
            )
            X_val_outer_final = pd.DataFrame(
                X_val_outer_np[:, top_feature_indices],
                columns=[f"Feature_{idx}" for idx in top_feature_indices]
            )

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_final, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_final)
            y_prob_outer = model_outer.predict_proba(X_val_outer_final)[:, 1]

            acc_outer = accuracy_score(y_val_outer, y_pred_outer)
            sens_outer = recall_score(y_val_outer, y_pred_outer, zero_division=0)
            spec_outer = calculate_specificity(y_val_outer, y_pred_outer)
            f1_outer = f1_score(y_val_outer, y_pred_outer, zero_division=0)
            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer)
            auc_outer = auc(fpr, tpr)

            outer_acc_list.append(acc_outer)
            outer_sens_list.append(sens_outer)
            outer_spec_list.append(spec_outer)
            outer_f1_list.append(f1_outer)
            outer_auc_list.append(auc_outer)

        # --- Aggregate over outer folds for this repeat ---
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {repeat}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        results.append({
            "Repeat": repeat + 1,
            "Mean Inner Accuracy": mean_inner_acc_repeat,
            "Outer CV Accuracy": mean(outer_acc_list),
            "Outer CV Sensitivity": mean(outer_sens_list),
            "Outer CV Specificity": mean(outer_spec_list),
            "Outer CV F1 Score": mean(outer_f1_list),
            "Outer CV AUC": mean(outer_auc_list),
        })

    # --- Save all results ---
    results_df = pd.DataFrame(results)
    excel_file = "heart_disease_entropy_info_gain_top10_nestedCV_innerAcc.xlsx"
    writer = pd.ExcelWriter(excel_file, engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    for metric in [
        "Mean Inner Accuracy",
        "Outer CV Accuracy",
        "Outer CV Sensitivity",
        "Outer CV Specificity",
        "Outer CV F1 Score",
        "Outer CV AUC",
    ]:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric].dropna(), bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()

        img_path = f"{metric}_hist.png"
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f"{metric[:25]}_Hist")  # sheet name length safety
        worksheet.insert_image("B2", img_path)

    writer.close()
    print(f"✅ All runs complete! Results saved to {excel_file}")

    # Breast_Cancer_Modelling_entropy_info_gain_top10_nestedCV_innerAcc.py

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
    y_raw = data['Status']  # e.g. 'Alive' / 'Dead'

    print("Target labels:", y_raw.unique())


    # --- Entropy-based Feature Ranking ---
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return -np.sum(probabilities * np.log2(probabilities + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_entropy = entropy(y)

        unique_values, indices = np.unique(X[:, feature_index], return_inverse=True)
        weighted_entropy = 0.0

        for value in unique_values:
            value_idx = np.where(unique_values == value)[0][0]
            child_indices = np.where(indices == value_idx)[0]
            child_y = y[child_indices]
            weighted_entropy += (len(child_y) / len(y)) * entropy(child_y)

        return parent_entropy - weighted_entropy


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k columns
        - list of selected feature indices
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gain = information_gain(X, y, feature_index)
            gains.append((feature_index, gain))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f"Feature_{idx}" for idx in top_features]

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
        # Treat 'Dead' as negative, 'Alive' as positive
        cm = confusion_matrix(y_true, y_pred, labels=['Dead', 'Alive'])
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) != 0 else 0
        else:
            specificity = 0
        return specificity


    # --- Nested CV settings ---
    repeats = 100  # ⚡ set to 1000 for full run
    outer_folds = 10
    inner_folds = 10

    results = []

    for repeat in range(repeats):
        print(f"\n=== Repeat {repeat} ===")

        outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=repeat)

        outer_acc_list = []
        outer_sens_list = []
        outer_spec_list = []
        outer_f1_list = []
        outer_auc_list = []

        # for Mean Inner Accuracy
        all_inner_fold_acc = []

        for fold_idx, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # --- Inner CV: rank features via info gain ---
            inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=repeat)

            feature_votes = []
            inner_acc = []

            for train_idx_inner, val_idx_inner in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[train_idx_inner].copy()
                y_train_inner = y_train_outer.iloc[train_idx_inner].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[val_idx_inner].copy()
                y_val_inner = y_train_outer.iloc[val_idx_inner].copy()

                # preprocess (numeric + impute)
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_train_inner_np = X_train_inner.to_numpy()

                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # rank features on inner-train
                X_train_inner_selected, top_features = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
                feature_votes.extend(top_features)

                # build inner validation sets with same feature indices
                X_val_inner = handle_missing_values(X_val_inner_raw)
                X_val_inner_np = X_val_inner.to_numpy()
                X_val_inner_selected = pd.DataFrame(
                    X_val_inner_np[:, top_features],
                    columns=[f"Feature_{idx}" for idx in top_features]
                )

                # train & evaluate on inner fold
                model_inner = MultinomialNB()
                model_inner.fit(X_train_inner_selected, y_train_inner)

                y_val_inner_pred = model_inner.predict(X_val_inner_selected)
                acc_inner = accuracy_score(y_val_inner, y_val_inner_pred)
                inner_acc.append(acc_inner)

            # Mean inner accuracy for this outer fold
            mean_inner_this_outer = mean(inner_acc)
            all_inner_fold_acc.append(mean_inner_this_outer)
            print(f"  Outer fold {fold_idx}: mean inner accuracy = {mean_inner_this_outer:.4f}")

            # Majority vote for top 10 features from inner folds
            feature_counts = np.bincount(feature_votes)
            top_feature_indices = np.argsort(feature_counts)[::-1][:10]

            # --- Outer evaluation using selected top 10 features ---
            X_train_outer_proc = handle_missing_values(X_train_outer_raw)
            X_train_outer_np = X_train_outer_proc.to_numpy()

            X_val_outer_proc = handle_missing_values(X_val_outer_raw)
            X_val_outer_np = X_val_outer_proc.to_numpy()

            X_train_outer_final = pd.DataFrame(
                X_train_outer_np[:, top_feature_indices],
                columns=[f"Feature_{idx}" for idx in top_feature_indices]
            )
            X_val_outer_final = pd.DataFrame(
                X_val_outer_np[:, top_feature_indices],
                columns=[f"Feature_{idx}" for idx in top_feature_indices]
            )

            model_outer = MultinomialNB()
            model_outer.fit(X_train_outer_final, y_train_outer)

            y_pred_outer = model_outer.predict(X_val_outer_final)
            # probability for 'Alive' class
            class_alive_idx = list(model_outer.classes_).index('Alive')
            y_prob_outer = model_outer.predict_proba(X_val_outer_final)[:, class_alive_idx]

            acc_outer = accuracy_score(y_val_outer, y_pred_outer)
            sens_outer = recall_score(y_val_outer, y_pred_outer, pos_label='Alive', zero_division=0)
            spec_outer = calculate_specificity(y_val_outer, y_pred_outer)
            f1_outer = f1_score(y_val_outer, y_pred_outer, pos_label='Alive', zero_division=0)
            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label='Alive')
            auc_outer = auc(fpr, tpr)

            outer_acc_list.append(acc_outer)
            outer_sens_list.append(sens_outer)
            outer_spec_list.append(spec_outer)
            outer_f1_list.append(f1_outer)
            outer_auc_list.append(auc_outer)

        # --- Aggregate over outer folds for this repeat ---
        mean_inner_acc_repeat = mean(all_inner_fold_acc)
        print(f"Repeat {repeat}: Mean Inner Accuracy over all outer folds = {mean_inner_acc_repeat:.4f}")

        results.append({
            'Repeat': repeat + 1,
            'Mean Inner Accuracy': mean_inner_acc_repeat,
            'Outer CV Accuracy': mean(outer_acc_list),
            'Outer CV Sensitivity': mean(outer_sens_list),
            'Outer CV Specificity': mean(outer_spec_list),
            'Outer CV F1 Score': mean(outer_f1_list),
            'Outer CV AUC': mean(outer_auc_list),
        })

    # --- Save all results ---
    results_df = pd.DataFrame(results)
    excel_file = 'Breast_Cancer_entropy_info_gain_top10_nestedCV_innerAcc.xlsx'
    writer = pd.ExcelWriter(excel_file, engine='xlsxwriter')
    results_df.to_excel(writer, sheet_name='Metrics', index=False)
    workbook = writer.book

    for metric in [
        'Mean Inner Accuracy',
        'Outer CV Accuracy',
        'Outer CV Sensitivity',
        'Outer CV Specificity',
        'Outer CV F1 Score',
        'Outer CV AUC'
    ]:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric].dropna(), bins=30, orientation='horizontal', color='skyblue')
        plt.xlabel('Frequency')
        plt.ylabel(metric)
        plt.title(f'Histogram of {metric}')
        plt.tight_layout()

        img_path = f'{metric}_hist.png'
        plt.savefig(img_path)
        plt.close()

        worksheet = workbook.add_worksheet(f'{metric[:25]}_Hist')  # keep sheet name <= 31 chars
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All runs complete! Results saved to {excel_file}')

    # survey lung cancer_entropy_info_gain_top10_1000x.py

    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
    from sklearn.impute import SimpleImputer
    from numpy import mean
    import xlsxwriter

    # ================================
    # Load Data
    # ================================
    data = pd.read_csv("survey lung cancer.csv")
    X_raw = data.iloc[:, :-1]
    y_raw = data["LUNG_CANCER"]  # YES / NO

    print("Target Labels:", y_raw.unique())


    # ================================
    # ENTROPY & INFORMATION GAIN
    # ================================
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        return -np.sum(p * np.log2(p + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_e = entropy(y)

        unique_vals, inverse_idx = np.unique(X[:, feature_index], return_inverse=True)
        weighted = 0
        for value in unique_vals:
            idx = np.where(unique_vals == value)[0][0]
            child_idx = np.where(inverse_idx == idx)[0]
            child_y = y[child_idx]
            weighted += (len(child_y) / len(y)) * entropy(child_y)

        return parent_e - weighted


    def rank_information_gain(X, y, top_k=10):
        y = np.array(y)
        gains = []

        for f in range(X.shape[1]):
            gains.append((f, information_gain(X, y, f)))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]

        X_selected = X[:, top_features]
        names = [f"Feature_{idx}" for idx in top_features]

        return pd.DataFrame(X_selected, columns=names), top_features


    # ================================
    # Utilities
    # ================================
    def handle_missing_values(X):
        num = X.select_dtypes(include=[np.number]).columns
        Xn = X[num].copy()

        if not Xn.empty:
            imp = SimpleImputer(strategy="mean")
            Xn = pd.DataFrame(imp.fit_transform(Xn), columns=num)

        return Xn


    def calculate_specificity(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred, labels=["NO", "YES"])
        if cm.shape != (2, 2):
            return 0
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # ================================
    # NESTED CV SETTINGS
    # ================================
    repeats = 100  # ⚡ Change to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    # ================================
    # MAIN LOOP
    # ================================
    for rep in range(repeats):
        print(f"\n=== Repeat {rep} ===")

        outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=rep)

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        all_inner_means = []

        for fold, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):

            X_train_outer_raw = X_raw.iloc[train_idx_outer]
            y_train_outer = y_raw.iloc[train_idx_outer]

            X_val_outer_raw = X_raw.iloc[val_idx_outer]
            y_val_outer = y_raw.iloc[val_idx_outer]

            # -----------------------------
            # INNER CV (Feature ranking)
            # -----------------------------
            inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=rep)

            votes = []
            inner_acc = []

            for tr_in, va_in in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner = handle_missing_values(X_train_outer_raw.iloc[tr_in])
                y_train_inner = y_train_outer.iloc[tr_in]

                X_val_inner = handle_missing_values(X_train_outer_raw.iloc[va_in])
                y_val_inner = y_train_outer.iloc[va_in]

                X_inner_np = X_train_inner.to_numpy()
                _, top_feats = rank_information_gain(X_inner_np, y_train_inner, top_k=10)
                votes.extend(top_feats)

                X_val_np = X_val_inner.to_numpy()
                X_train_sel = pd.DataFrame(X_inner_np[:, top_feats])
                X_val_sel = pd.DataFrame(X_val_np[:, top_feats])

                model_in = MultinomialNB()
                model_in.fit(X_train_sel, y_train_inner)
                y_pred_inner = model_in.predict(X_val_sel)

                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner = mean(inner_acc)
            all_inner_means.append(mean_inner)
            print(f"  Outer fold {fold}: Inner Mean ACC = {mean_inner:.4f}")

            # -----------------------------
            # Majority-vote top 10 features
            # -----------------------------
            counts = np.bincount(votes)
            top10 = np.argsort(counts)[::-1][:10]

            # -----------------------------
            # OUTER evaluation
            # -----------------------------
            X_train_out_np = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_out_np = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_final = pd.DataFrame(X_train_out_np[:, top10])
            X_val_final = pd.DataFrame(X_val_out_np[:, top10])

            model_out = MultinomialNB()
            model_out.fit(X_train_final, y_train_outer)

            y_pred_outer = model_out.predict(X_val_final)
            prob_idx = list(model_out.classes_).index("YES")
            y_prob_outer = model_out.predict_proba(X_val_final)[:, prob_idx]

            acc = accuracy_score(y_val_outer, y_pred_outer)
            sens = recall_score(y_val_outer, y_pred_outer, pos_label="YES", zero_division=0)
            spec = calculate_specificity(y_val_outer, y_pred_outer)
            f1s = f1_score(y_val_outer, y_pred_outer, pos_label="YES", zero_division=0)
            fpr, tpr, _ = roc_curve(y_val_outer, y_prob_outer, pos_label="YES")
            auc_score = auc(fpr, tpr)

            outer_acc.append(acc)
            outer_sens.append(sens)
            outer_spec.append(spec)
            outer_f1.append(f1s)
            outer_auc.append(auc_score)

        # ================================
        # STORE RESULTS FOR THIS REPEAT
        # ================================
        results.append({
            "Repeat": rep + 1,
            "Mean Inner Accuracy": mean(all_inner_means),
            "Outer CV Accuracy": mean(outer_acc),
            "Outer CV Sensitivity": mean(outer_sens),
            "Outer CV Specificity": mean(outer_spec),
            "Outer CV F1 Score": mean(outer_f1),
            "Outer CV AUC": mean(outer_auc),
        })

    # ================================
    # SAVE RESULTS + HISTOGRAMS
    # ================================
    results_df = pd.DataFrame(results)
    excel = "survey_lung_cancer_entropy_info_gain_top10_nestedCV_innerAcc.xlsx"

    writer = pd.ExcelWriter(excel, engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)

    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "Outer CV Accuracy",
        "Outer CV Sensitivity",
        "Outer CV Specificity",
        "Outer CV F1 Score",
        "Outer CV AUC"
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

        ws = workbook.add_worksheet(metric[:25] + "_Hist")
        ws.insert_image("B2", img_path)

    writer.close()
    print(f"✅ Completed! Saved to {excel}")

    # online_shoppers_intention_entropy_info_gain_top10_nestedCV_innerAcc.py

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

    # ================================
    # Load Data
    # ================================
    data = pd.read_csv("online_shoppers_intention.csv")
    X_raw = data.iloc[:, :-1]

    # Normalize labels to consistent strings 'TRUE' / 'FALSE'
    y_raw = data["Revenue"].astype(str).str.upper()
    print("Target labels:", y_raw.unique())

    POS_LABEL = "TRUE"  # positive class for metrics


    # ================================
    # Entropy & Information Gain
    # ================================
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        return -np.sum(p * np.log2(p + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_e = entropy(y)

        unique_vals, inverse_idx = np.unique(X[:, feature_index], return_inverse=True)
        weighted = 0.0
        for value in unique_vals:
            v_idx = np.where(unique_vals == value)[0][0]
            child_idx = np.where(inverse_idx == v_idx)[0]
            child_y = y[child_idx]
            weighted += (len(child_y) / len(y)) * entropy(child_y)

        return parent_e - weighted


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k columns
        - list of selected feature indices
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gains.append((feature_index, information_gain(X, y, feature_index)))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        names = [f"Feature_{idx}" for idx in top_features]

        return pd.DataFrame(X_selected, columns=names), top_features


    # ================================
    # Utilities
    # ================================
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()

        if not X_numeric.empty:
            imputer = SimpleImputer(strategy="mean")
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)

        return X_numeric


    def calculate_specificity(y_true, y_pred):
        # FALSE = negative, TRUE = positive
        cm = confusion_matrix(y_true, y_pred, labels=["FALSE", "TRUE"])
        if cm.shape != (2, 2):
            return 0
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # ================================
    # Nested CV Settings
    # ================================
    repeats = 100  # ⚡ set to 1000 for full run
    outer_folds = 10
    inner_folds = 10

    results = []

    # ================================
    # Main Nested CV Loop
    # ================================
    for rep in range(repeats):
        print(f"\n=== Repeat {rep} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=rep
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        all_inner_means = []

        for fold, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------------
            # Inner CV (feature ranking)
            # -----------------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=rep
            )

            votes = []
            inner_acc = []

            for tr_in, va_in in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[tr_in].copy()
                y_train_inner = y_train_outer.iloc[tr_in].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[va_in].copy()
                y_val_inner = y_train_outer.iloc[va_in].copy()

                # numeric + impute
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # Rank features on inner train
                X_train_inner_sel, top_feats = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
                votes.extend(top_feats)

                X_val_inner_np = X_val_inner.to_numpy()
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_feats],
                    columns=[f"Feature_{idx}" for idx in top_feats]
                )

                model_in = MultinomialNB()
                model_in.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_in.predict(X_val_inner_sel)

                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner = mean(inner_acc)
            all_inner_means.append(mean_inner)
            print(f"  Outer fold {fold}: Mean inner accuracy = {mean_inner:.4f}")

            # -----------------------------
            # Majority-vote top 10 features
            # -----------------------------
            feature_counts = np.bincount(votes)
            top10 = np.argsort(feature_counts)[::-1][:10]

            # -----------------------------
            # Outer evaluation
            # -----------------------------
            X_train_outer_np = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_np = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_final = pd.DataFrame(
                X_train_outer_np[:, top10],
                columns=[f"Feature_{idx}" for idx in top10]
            )
            X_val_final = pd.DataFrame(
                X_val_outer_np[:, top10],
                columns=[f"Feature_{idx}" for idx in top10]
            )

            model_out = MultinomialNB()
            model_out.fit(X_train_final, y_train_outer)

            y_pred_outer = model_out.predict(X_val_final)
            class_pos_idx = list(model_out.classes_).index(POS_LABEL)
            y_prob_outer = model_out.predict_proba(X_val_final)[:, class_pos_idx]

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

        # ================================
        # Store results for this repeat
        # ================================
        results.append({
            "Repeat": rep + 1,
            "Mean Inner Accuracy": mean(all_inner_means),
            "Outer CV Accuracy": mean(outer_acc),
            "Outer CV Sensitivity": mean(outer_sens),
            "Outer CV Specificity": mean(outer_spec),
            "Outer CV F1 Score": mean(outer_f1),
            "Outer CV AUC": mean(outer_auc),
        })

    # ================================
    # Save results + histograms
    # ================================
    results_df = pd.DataFrame(results)
    excel_file = "online_shoppers_entropy_info_gain_top10_nestedCV_innerAcc.xlsx"

    writer = pd.ExcelWriter(excel_file, engine="xlsxwriter")
    results_df.to_excel(writer, sheet_name="Metrics", index=False)
    workbook = writer.book

    metrics = [
        "Mean Inner Accuracy",
        "Outer CV Accuracy",
        "Outer CV Sensitivity",
        "Outer CV Specificity",
        "Outer CV F1 Score",
        "Outer CV AUC",
    ]

    for metric in metrics:
        plt.figure(figsize=(6, 4))
        plt.hist(results_df[metric].dropna(), bins=30, orientation="horizontal", color="skyblue")
        plt.xlabel("Frequency")
        plt.ylabel(metric)
        plt.title(f"Histogram of {metric}")
        plt.tight_layout()

        img_path = f"{metric}_hist.png"
        plt.savefig(img_path)
        plt.close()

        ws = workbook.add_worksheet(metric[:25] + "_Hist")
        ws.insert_image("B2", img_path)

    writer.close()
    print(f"✅ All runs complete! Results saved to {excel_file}")




    # WA_Fn-UseC_Telco-Customer-Churn_entropy_info_gain_top10_nestedCV_innerAcc.py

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

    # ================================
    # Load Data
    # ================================
    data = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
    X_raw = data.iloc[:, :-1]

    # Normalize labels; expect "Yes"/"No"
    y_raw = data['Churn'].astype(str).str.capitalize()
    print("Target labels:", y_raw.unique())

    POS_LABEL = 'Yes'  # churned


    # ================================
    # Entropy-based Feature Ranking
    # ================================
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return -np.sum(probabilities * np.log2(probabilities + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_entropy = entropy(y)

        unique_values, indices = np.unique(X[:, feature_index], return_inverse=True)
        weighted_entropy = 0.0

        for value in unique_values:
            value_idx = np.where(unique_values == value)[0][0]
            child_indices = np.where(indices == value_idx)[0]
            child_y = y[child_indices]
            weighted_entropy += (len(child_y) / len(y)) * entropy(child_y)

        return parent_entropy - weighted_entropy


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k columns
        - list of selected feature indices
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gain = information_gain(X, y, feature_index)
            gains.append((feature_index, gain))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f'Feature_{idx}' for idx in top_features]

        return pd.DataFrame(X_selected, columns=col_names), top_features


    # ================================
    # Utilities
    # ================================
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()

        if not X_numeric.empty:
            imputer = SimpleImputer(strategy='mean')
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)

        return X_numeric


    def calculate_specificity(y_true, y_pred):
        # 'No' = non-churn, 'Yes' = churn
        cm = confusion_matrix(y_true, y_pred, labels=['No', 'Yes'])
        if cm.shape != (2, 2):
            return 0
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # ================================
    # Nested CV Settings
    # ================================
    repeats = 100  # ✅ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    # ================================
    # Main Nested CV Loop
    # ================================
    for rep in range(repeats):
        print(f"\n=== Repeat {rep} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=rep
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        all_inner_means = []

        for fold, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------------
            # Inner CV: feature ranking
            # -----------------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=rep
            )

            feature_votes = []
            inner_acc = []

            for tr_in, va_in in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[tr_in].copy()
                y_train_inner = y_train_outer.iloc[tr_in].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[va_in].copy()
                y_val_inner = y_train_outer.iloc[va_in].copy()

                # numeric + impute
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # rank features on inner-train
                X_train_inner_sel, top_feats = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
                feature_votes.extend(top_feats)

                X_val_inner_np = X_val_inner.to_numpy()
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_feats],
                    columns=[f'Feature_{idx}' for idx in top_feats]
                )

                model_in = MultinomialNB()
                model_in.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_in.predict(X_val_inner_sel)

                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner = mean(inner_acc)
            all_inner_means.append(mean_inner)
            print(f"  Outer fold {fold}: Mean inner accuracy = {mean_inner:.4f}")

            # -----------------------------
            # Majority-vote top 10 features
            # -----------------------------
            feature_counts = np.bincount(feature_votes)
            top10 = np.argsort(feature_counts)[::-1][:10]

            # -----------------------------
            # Outer evaluation
            # -----------------------------
            X_train_outer_np = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_np = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_final = pd.DataFrame(
                X_train_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )
            X_val_final = pd.DataFrame(
                X_val_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )

            model_out = MultinomialNB()
            model_out.fit(X_train_final, y_train_outer)

            y_pred_outer = model_out.predict(X_val_final)
            class_pos_idx = list(model_out.classes_).index(POS_LABEL)
            y_prob_outer = model_out.predict_proba(X_val_final)[:, class_pos_idx]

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

        # ================================
        # Store results for this repeat
        # ================================
        results.append({
            'Repeat': rep + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # ================================
    # Save results + histograms
    # ================================
    results_df = pd.DataFrame(results)
    excel_file = 'WA_Fn-UseC_-Telco-Customer-Churn_entropy_info_gain_top10_nestedCV_innerAcc.xlsx'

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
    print(f'✅ All runs complete! Results saved to {excel_file}')

    # spambase_entropy_info_gain_top10_nestedCV_innerAcc.py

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

    # ================================
    # Load Data
    # ================================
    data = pd.read_csv('spambase.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['spam'].astype(int)  # 0 = non-spam, 1 = spam
    print("Target labels:", y_raw.unique())

    POS_LABEL = 1  # spam is positive class


    # ================================
    # Entropy-based Feature Ranking
    # ================================
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return -np.sum(probabilities * np.log2(probabilities + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_entropy = entropy(y)

        unique_values, indices = np.unique(X[:, feature_index], return_inverse=True)
        weighted_entropy = 0.0

        for value in unique_values:
            value_idx = np.where(unique_values == value)[0][0]
            child_indices = np.where(indices == value_idx)[0]
            child_y = y[child_indices]
            weighted_entropy += (len(child_y) / len(y)) * entropy(child_y)

        return parent_entropy - weighted_entropy


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k columns
        - list of selected feature indices
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gain = information_gain(X, y, feature_index)
            gains.append((feature_index, gain))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f'Feature_{idx}' for idx in top_features]

        return pd.DataFrame(X_selected, columns=col_names), top_features


    # ================================
    # Utilities
    # ================================
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()

        if not X_numeric.empty:
            imputer = SimpleImputer(strategy='mean')
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)

        return X_numeric


    def calculate_specificity(y_true, y_pred):
        # 0 = non-spam (negative), 1 = spam (positive)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        if cm.shape != (2, 2):
            return 0
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # ================================
    # Nested CV Settings
    # ================================
    repeats = 100  # ⚡ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    # ================================
    # Main Nested CV Loop
    # ================================
    for rep in range(repeats):
        print(f"\n=== Repeat {rep} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=rep
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        all_inner_means = []

        for fold, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------------
            # Inner CV: feature ranking
            # -----------------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=rep
            )

            feature_votes = []
            inner_acc = []

            for tr_in, va_in in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[tr_in].copy()
                y_train_inner = y_train_outer.iloc[tr_in].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[va_in].copy()
                y_val_inner = y_train_outer.iloc[va_in].copy()

                # numeric + impute
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # rank features on inner-train
                X_train_inner_sel, top_feats = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
                feature_votes.extend(top_feats)

                X_val_inner_np = X_val_inner.to_numpy()
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_feats],
                    columns=[f'Feature_{idx}' for idx in top_feats]
                )

                model_in = MultinomialNB()
                model_in.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_in.predict(X_val_inner_sel)

                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner = mean(inner_acc)
            all_inner_means.append(mean_inner)
            print(f"  Outer fold {fold}: Mean inner accuracy = {mean_inner:.4f}")

            # -----------------------------
            # Majority-vote top 10 features
            # -----------------------------
            feature_counts = np.bincount(feature_votes)
            top10 = np.argsort(feature_counts)[::-1][:10]

            # -----------------------------
            # Outer evaluation
            # -----------------------------
            X_train_outer_np = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_np = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_final = pd.DataFrame(
                X_train_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )
            X_val_final = pd.DataFrame(
                X_val_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )

            model_out = MultinomialNB()
            model_out.fit(X_train_final, y_train_outer)

            y_pred_outer = model_out.predict(X_val_final)
            class_pos_idx = list(model_out.classes_).index(POS_LABEL)
            y_prob_outer = model_out.predict_proba(X_val_final)[:, class_pos_idx]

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

        # ================================
        # Store results for this repeat
        # ================================
        results.append({
            'Repeat': rep + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # ================================
    # Save results + histograms
    # ================================
    results_df = pd.DataFrame(results)
    excel_file = 'spambase_entropy_info_gain_top10_nestedCV_innerAcc.xlsx'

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
    print(f'✅ All runs complete! Results saved to {excel_file}')







    # TUANDROMD_entropy_info_gain_top10_nestedCV_innerAcc.py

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

    # ================================
    # Load Data
    # ================================
    data = pd.read_csv('TUANDROMD.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['Label'].astype(int)  # expected [0, 1]
    print("Target labels:", y_raw.unique())

    POS_LABEL = 1  # treat class "1" as positive


    # ================================
    # Entropy-based Feature Ranking
    # ================================
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return -np.sum(probabilities * np.log2(probabilities + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_entropy = entropy(y)

        unique_values, indices = np.unique(X[:, feature_index], return_inverse=True)
        weighted_entropy = 0.0

        for value in unique_values:
            value_idx = np.where(unique_values == value)[0][0]
            child_indices = np.where(indices == value_idx)[0]
            child_y = y[child_indices]
            weighted_entropy += (len(child_y) / len(y)) * entropy(child_y)

        return parent_entropy - weighted_entropy


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k columns
        - list of selected feature indices
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gain = information_gain(X, y, feature_index)
            gains.append((feature_index, gain))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f'Feature_{idx}' for idx in top_features]

        return pd.DataFrame(X_selected, columns=col_names), top_features


    # ================================
    # Utilities
    # ================================
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()

        if not X_numeric.empty:
            imputer = SimpleImputer(strategy='mean')
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)

        return X_numeric


    def calculate_specificity(y_true, y_pred):
        # 0 = negative, 1 = positive
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        if cm.shape != (2, 2):
            return 0
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # ================================
    # Nested CV Settings
    # ================================
    repeats = 100  # ⚡ set to 1000 for full run
    outer_folds = 10
    inner_folds = 10

    results = []

    # ================================
    # Main Nested CV Loop
    # ================================
    for rep in range(repeats):
        print(f"\n=== Repeat {rep} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=rep
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        all_inner_means = []

        for fold, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------------
            # Inner CV: feature ranking
            # -----------------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=rep
            )

            feature_votes = []
            inner_acc = []

            for tr_in, va_in in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[tr_in].copy()
                y_train_inner = y_train_outer.iloc[tr_in].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[va_in].copy()
                y_val_inner = y_train_outer.iloc[va_in].copy()

                # numeric + impute
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # rank features on inner-train
                X_train_inner_sel, top_feats = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
                feature_votes.extend(top_feats)

                X_val_inner_np = X_val_inner.to_numpy()
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_feats],
                    columns=[f'Feature_{idx}' for idx in top_feats]
                )

                model_in = MultinomialNB()
                model_in.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_in.predict(X_val_inner_sel)

                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner = mean(inner_acc)
            all_inner_means.append(mean_inner)
            print(f"  Outer fold {fold}: Mean inner accuracy = {mean_inner:.4f}")

            # -----------------------------
            # Majority-vote top 10 features
            # -----------------------------
            feature_counts = np.bincount(feature_votes)
            top10 = np.argsort(feature_counts)[::-1][:10]

            # -----------------------------
            # Outer evaluation
            # -----------------------------
            X_train_outer_np = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_np = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_final = pd.DataFrame(
                X_train_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )
            X_val_final = pd.DataFrame(
                X_val_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )

            model_out = MultinomialNB()
            model_out.fit(X_train_final, y_train_outer)

            y_pred_outer = model_out.predict(X_val_final)
            class_pos_idx = list(model_out.classes_).index(POS_LABEL)
            y_prob_outer = model_out.predict_proba(X_val_final)[:, class_pos_idx]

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

        # ================================
        # Store results for this repeat
        # ================================
        results.append({
            'Repeat': rep + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # ================================
    # Save results + histograms
    # ================================
    results_df = pd.DataFrame(results)
    excel_file = 'TUANDROMD_entropy_info_gain_top10_nestedCV_innerAcc.xlsx'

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
    print(f'✅ All runs complete! Results saved to {excel_file}')

    # Bank_Personal_Loan_Modelling_entropy_info_gain_top10_nestedCV_innerAcc.py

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

    # ================================
    # Load Data
    # ================================
    data = pd.read_csv('Bank_Personal_Loan_Modelling.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['Personal Loan'].astype(int)
    print("Target labels:", y_raw.unique())  # Expect [0 1]

    POS_LABEL = 1  # 1 = took personal loan (positive)


    # ================================
    # Entropy-based Feature Ranking
    # ================================
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return -np.sum(probabilities * np.log2(probabilities + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_entropy = entropy(y)

        unique_values, indices = np.unique(X[:, feature_index], return_inverse=True)
        weighted_entropy = 0.0

        for value in unique_values:
            value_idx = np.where(unique_values == value)[0][0]
            child_indices = np.where(indices == value_idx)[0]
            child_y = y[child_indices]
            weighted_entropy += (len(child_y) / len(y)) * entropy(child_y)

        return parent_entropy - weighted_entropy


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k columns
        - list of selected feature indices
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gain = information_gain(X, y, feature_index)
            gains.append((feature_index, gain))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f'Feature_{idx}' for idx in top_features]

        return pd.DataFrame(X_selected, columns=col_names), top_features


    # ================================
    # Utilities
    # ================================
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()

        if not X_numeric.empty:
            imputer = SimpleImputer(strategy='mean')
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)
            # Shift to non-negative for MultinomialNB
            X_numeric = X_numeric - X_numeric.min().min()

        return X_numeric


    def calculate_specificity(y_true, y_pred):
        # 0 = no loan (negative), 1 = loan (positive)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        if cm.shape != (2, 2):
            return 0
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # ================================
    # Nested CV Settings
    # ================================
    repeats = 100  # ⚡ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    # ================================
    # Main Nested CV Loop
    # ================================
    for rep in range(repeats):
        print(f"\n=== Repeat {rep} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=rep
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        all_inner_means = []

        for fold, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------------
            # Inner CV: feature ranking
            # -----------------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=rep
            )

            feature_votes = []
            inner_acc = []

            for tr_in, va_in in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[tr_in].copy()
                y_train_inner = y_train_outer.iloc[tr_in].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[va_in].copy()
                y_val_inner = y_train_outer.iloc[va_in].copy()

                # numeric + impute + shift non-negative
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # rank features on inner-train
                X_train_inner_sel, top_feats = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
                feature_votes.extend(top_feats)

                X_val_inner_np = X_val_inner.to_numpy()
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_feats],
                    columns=[f'Feature_{idx}' for idx in top_feats]
                )

                model_in = MultinomialNB()
                model_in.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_in.predict(X_val_inner_sel)

                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner = mean(inner_acc)
            all_inner_means.append(mean_inner)
            print(f"  Outer fold {fold}: Mean inner accuracy = {mean_inner:.4f}")

            # -----------------------------
            # Majority-vote top 10 features
            # -----------------------------
            feature_counts = np.bincount(feature_votes)
            top10 = np.argsort(feature_counts)[::-1][:10]

            # -----------------------------
            # Outer evaluation
            # -----------------------------
            X_train_outer_np = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_np = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_final = pd.DataFrame(
                X_train_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )
            X_val_final = pd.DataFrame(
                X_val_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )

            model_out = MultinomialNB()
            model_out.fit(X_train_final, y_train_outer)

            y_pred_outer = model_out.predict(X_val_final)
            class_pos_idx = list(model_out.classes_).index(POS_LABEL)
            y_prob_outer = model_out.predict_proba(X_val_final)[:, class_pos_idx]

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

        # ================================
        # Store results for this repeat
        # ================================
        results.append({
            'Repeat': rep + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # ================================
    # Save results + histograms
    # ================================
    results_df = pd.DataFrame(results)
    excel_file = 'Bank_Personal_Loan_Modelling_entropy_info_gain_top10_nestedCV_innerAcc.xlsx'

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
    print(f'✅ All runs complete! Results saved to {excel_file}')

    # UCI_Credit_Card_entropy_info_gain_top10_nestedCV_innerAcc.py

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

    # ================================
    # Load Data
    # ================================
    data = pd.read_csv('UCI_Credit_Card.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['default.payment.next.month'].astype(int)
    print("Target labels:", y_raw.unique())  # Expect [0 1]

    POS_LABEL = 1  # 1 = default, positive class


    # ================================
    # Entropy-based Feature Ranking
    # ================================
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return -np.sum(probabilities * np.log2(probabilities + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_entropy = entropy(y)

        unique_values, indices = np.unique(X[:, feature_index], return_inverse=True)
        weighted_entropy = 0.0

        for value in unique_values:
            value_idx = np.where(unique_values == value)[0][0]
            child_indices = np.where(indices == value_idx)[0]
            child_y = y[child_indices]
            weighted_entropy += (len(child_y) / len(y)) * entropy(child_y)

        return parent_entropy - weighted_entropy


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k columns
        - list of selected feature indices
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gain = information_gain(X, y, feature_index)
            gains.append((feature_index, gain))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f'Feature_{idx}' for idx in top_features]

        return pd.DataFrame(X_selected, columns=col_names), top_features


    # ================================
    # Utilities
    # ================================
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()

        if not X_numeric.empty:
            imputer = SimpleImputer(strategy='mean')
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)
            # Shift to non-negative for MultinomialNB
            X_numeric = X_numeric - X_numeric.min().min()

        return X_numeric


    def calculate_specificity(y_true, y_pred):
        # 0 = non-default (negative), 1 = default (positive)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        if cm.shape != (2, 2):
            return 0
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # ================================
    # Nested CV Settings
    # ================================
    repeats = 100  # ⚡ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    # ================================
    # Main Nested CV Loop
    # ================================
    for rep in range(repeats):
        print(f"\n=== Repeat {rep} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=rep
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        all_inner_means = []

        for fold, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------------
            # Inner CV: feature ranking
            # -----------------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=rep
            )

            feature_votes = []
            inner_acc = []

            for tr_in, va_in in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[tr_in].copy()
                y_train_inner = y_train_outer.iloc[tr_in].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[va_in].copy()
                y_val_inner = y_train_outer.iloc[va_in].copy()

                # numeric + impute + shift non-negative
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # rank features on inner-train
                X_train_inner_sel, top_feats = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
                feature_votes.extend(top_feats)

                X_val_inner_np = X_val_inner.to_numpy()
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_feats],
                    columns=[f'Feature_{idx}' for idx in top_feats]
                )

                model_in = MultinomialNB()
                model_in.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_in.predict(X_val_inner_sel)

                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner = mean(inner_acc)
            all_inner_means.append(mean_inner)
            print(f"  Outer fold {fold}: Mean inner accuracy = {mean_inner:.4f}")

            # -----------------------------
            # Majority-vote top 10 features
            # -----------------------------
            feature_counts = np.bincount(feature_votes)
            top10 = np.argsort(feature_counts)[::-1][:10]

            # -----------------------------
            # Outer evaluation
            # -----------------------------
            X_train_outer_np = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_np = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_final = pd.DataFrame(
                X_train_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )
            X_val_final = pd.DataFrame(
                X_val_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )

            model_out = MultinomialNB()
            model_out.fit(X_train_final, y_train_outer)

            y_pred_outer = model_out.predict(X_val_final)
            class_pos_idx = list(model_out.classes_).index(POS_LABEL)
            y_prob_outer = model_out.predict_proba(X_val_final)[:, class_pos_idx]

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

        # ================================
        # Store results for this repeat
        # ================================
        results.append({
            'Repeat': rep + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # ================================
    # Save results + histograms
    # ================================
    results_df = pd.DataFrame(results)
    excel_file = 'UCI_Credit_Card_entropy_info_gain_top10_nestedCV_innerAcc.xlsx'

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
    print(f'✅ All runs complete! Results saved to {excel_file}')

    # risk_factors_cervical_cancer_entropy_info_gain_top10_nestedCV_innerAcc.py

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

    # ================================
    # Load Data
    # ================================
    data = pd.read_csv('risk_factors_cervical_cancer.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['Biopsy'].astype(int)
    print("Target labels:", y_raw.unique())  # Expect [0 1]

    POS_LABEL = 1  # 1 = positive biopsy (positive class)


    # ================================
    # Entropy-based Feature Ranking
    # ================================
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return -np.sum(probabilities * np.log2(probabilities + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_entropy = entropy(y)

        unique_values, indices = np.unique(X[:, feature_index], return_inverse=True)
        weighted_entropy = 0.0

        for value in unique_values:
            value_idx = np.where(unique_values == value)[0][0]
            child_indices = np.where(indices == value_idx)[0]
            child_y = y[child_indices]
            weighted_entropy += (len(child_y) / len(y)) * entropy(child_y)

        return parent_entropy - weighted_entropy


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k columns
        - list of selected feature indices
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gain = information_gain(X, y, feature_index)
            gains.append((feature_index, gain))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f'Feature_{idx}' for idx in top_features]

        return pd.DataFrame(X_selected, columns=col_names), top_features


    # ================================
    # Utilities
    # ================================
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()

        if not X_numeric.empty:
            imputer = SimpleImputer(strategy='mean')
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)
            # Shift to non-negative for MultinomialNB
            X_numeric = X_numeric - X_numeric.min().min()

        return X_numeric


    def calculate_specificity(y_true, y_pred):
        # 0 = negative biopsy, 1 = positive biopsy
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        if cm.shape != (2, 2):
            return 0
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # ================================
    # Nested CV Settings
    # ================================
    repeats = 100  # ⚡ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    # ================================
    # Main Nested CV Loop
    # ================================
    for rep in range(repeats):
        print(f"\n=== Repeat {rep} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=rep
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        all_inner_means = []

        for fold, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------------
            # Inner CV: feature ranking
            # -----------------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=rep
            )

            feature_votes = []
            inner_acc = []

            for tr_in, va_in in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[tr_in].copy()
                y_train_inner = y_train_outer.iloc[tr_in].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[va_in].copy()
                y_val_inner = y_train_outer.iloc[va_in].copy()

                # numeric + impute + shift non-negative
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # rank features on inner-train
                X_train_inner_sel, top_feats = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
                feature_votes.extend(top_feats)

                X_val_inner_np = X_val_inner.to_numpy()
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_feats],
                    columns=[f'Feature_{idx}' for idx in top_feats]
                )

                model_in = MultinomialNB()
                model_in.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_in.predict(X_val_inner_sel)

                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner = mean(inner_acc)
            all_inner_means.append(mean_inner)
            print(f"  Outer fold {fold}: Mean inner accuracy = {mean_inner:.4f}")

            # -----------------------------
            # Majority-vote top 10 features
            # -----------------------------
            feature_counts = np.bincount(feature_votes)
            top10 = np.argsort(feature_counts)[::-1][:10]

            # -----------------------------
            # Outer evaluation
            # -----------------------------
            X_train_outer_np = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_np = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_final = pd.DataFrame(
                X_train_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )
            X_val_final = pd.DataFrame(
                X_val_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )

            model_out = MultinomialNB()
            model_out.fit(X_train_final, y_train_outer)

            y_pred_outer = model_out.predict(X_val_final)
            class_pos_idx = list(model_out.classes_).index(POS_LABEL)
            y_prob_outer = model_out.predict_proba(X_val_final)[:, class_pos_idx]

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

        # ================================
        # Store results for this repeat
        # ================================
        results.append({
            'Repeat': rep + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # ================================
    # Save results + histograms
    # ================================
    results_df = pd.DataFrame(results)
    excel_file = 'risk_factors_cervical_cancer_entropy_info_gain_top10_nestedCV_innerAcc.xlsx'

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
    print(f'✅ All runs complete! Results saved to {excel_file}')

    # DIA_trainingset_RDKit_descriptors_entropy_info_gain_top10_nestedCV_innerAcc.py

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

    # ================================
    # Load Data
    # ================================
    data = pd.read_csv('DIA_trainingset_RDKit_descriptors.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['Label']
    print("Target labels:", y_raw.unique())  # Should be [0 1] or similar

    POS_LABEL = 1  # positive class


    # ================================
    # Entropy-based Feature Ranking
    # ================================
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return -np.sum(probabilities * np.log2(probabilities + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_entropy = entropy(y)

        unique_values, indices = np.unique(X[:, feature_index], return_inverse=True)
        weighted_entropy = 0.0

        for value in unique_values:
            value_idx = np.where(unique_values == value)[0][0]
            child_indices = np.where(indices == value_idx)[0]
            child_y = y[child_indices]
            weighted_entropy += (len(child_y) / len(y)) * entropy(child_y)

        return parent_entropy - weighted_entropy


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k columns
        - list of selected feature indices
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gain = information_gain(X, y, feature_index)
            gains.append((feature_index, gain))

        gains.sort(key=lambda x: x[1], reverse=True)
        top_features = [idx for idx, _ in gains[:top_k]]
        X_selected = X[:, top_features]
        col_names = [f'Feature_{idx}' for idx in top_features]

        return pd.DataFrame(X_selected, columns=col_names), top_features


    # ================================
    # Utilities
    # ================================
    def handle_missing_values(X):
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols].copy()

        if not X_numeric.empty:
            imputer = SimpleImputer(strategy='mean')
            X_numeric = pd.DataFrame(imputer.fit_transform(X_numeric), columns=numeric_cols)
            # shift to non-negative for MultinomialNB
            X_numeric = X_numeric - X_numeric.min().min()

        return X_numeric


    def calculate_specificity(y_true, y_pred):
        # assume binary labels [0, 1]
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        if cm.shape != (2, 2):
            return 0
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0


    # ================================
    # Nested CV Settings
    # ================================
    repeats = 100  # ⚡ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    # ================================
    # Main Nested CV Loop
    # ================================
    for rep in range(repeats):
        print(f"\n=== Repeat {rep} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=rep
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        all_inner_means = []

        for fold, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # -----------------------------
            # Inner CV: feature ranking
            # -----------------------------
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=rep
            )

            feature_votes = []
            inner_acc = []

            for tr_in, va_in in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[tr_in].copy()
                y_train_inner = y_train_outer.iloc[tr_in].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[va_in].copy()
                y_val_inner = y_train_outer.iloc[va_in].copy()

                # numeric + impute + shift to non-negative
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # rank features on inner-train
                X_train_inner_sel, top_feats = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
                feature_votes.extend(top_feats)

                X_val_inner_np = X_val_inner.to_numpy()
                X_val_inner_sel = pd.DataFrame(
                    X_val_inner_np[:, top_feats],
                    columns=[f'Feature_{idx}' for idx in top_feats]
                )

                model_in = MultinomialNB()
                model_in.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_in.predict(X_val_inner_sel)

                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner = mean(inner_acc)
            all_inner_means.append(mean_inner)
            print(f"  Outer fold {fold}: Mean inner accuracy = {mean_inner:.4f}")

            # -----------------------------
            # Majority-vote top 10 features
            # -----------------------------
            feature_counts = np.bincount(feature_votes)
            top10 = np.argsort(feature_counts)[::-1][:10]

            # -----------------------------
            # Outer evaluation with selected features
            # -----------------------------
            X_train_outer_np = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_np = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_final = pd.DataFrame(
                X_train_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )
            X_val_final = pd.DataFrame(
                X_val_outer_np[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )

            model_out = MultinomialNB()
            model_out.fit(X_train_final, y_train_outer)

            y_pred_outer = model_out.predict(X_val_final)
            class_pos_idx = list(model_out.classes_).index(POS_LABEL)
            y_prob_outer = model_out.predict_proba(X_val_final)[:, class_pos_idx]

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

        # ================================
        # Store results for this repeat
        # ================================
        results.append({
            'Repeat': rep + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # ================================
    # Save results + histograms
    # ================================
    results_df = pd.DataFrame(results)
    excel_file = 'DIA_trainingset_RDKit_descriptors_entropy_info_gain_top10_nestedCV_innerAcc.xlsx'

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
    print(f'✅ All runs complete! Results saved to {excel_file}')

    # bank-full_entropy_info_gain_top10_nestedCV_innerAcc.py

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
    data = pd.read_csv('bank-full.csv')
    X_raw = data.iloc[:, :-1]
    y_raw = data['y']

    print("Target labels:", y_raw.unique())  # Expect: ['no' 'yes']

    # ✅ Labels
    POS_LABEL = 'yes'
    NEG_LABEL = 'no'


    # --- Entropy-based Feature Ranking ---
    def entropy(y):
        values, counts = np.unique(y, return_counts=True)
        probabilities = counts / counts.sum()
        return -np.sum(probabilities * np.log2(probabilities + 1e-9))


    def information_gain(X, y, feature_index):
        y = np.array(y)
        parent_entropy = entropy(y)

        unique_values, indices = np.unique(X[:, feature_index], return_inverse=True)
        weighted_entropy = 0.0

        for value in unique_values:
            value_idx = np.where(unique_values == value)[0][0]
            child_indices = np.where(indices == value_idx)[0]
            child_y = y[child_indices]
            weighted_entropy += (len(child_y) / len(y)) * entropy(child_y)

        return parent_entropy - weighted_entropy


    def rank_information_gain(X, y, top_k=10):
        """
        Rank features by information gain and return:
        - DataFrame with selected top_k features
        - list of their indices
        """
        y = np.array(y)
        gains = []

        for feature_index in range(X.shape[1]):
            gain = information_gain(X, y, feature_index)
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
            # Shift to non-negative for MultinomialNB
            X_numeric = X_numeric - X_numeric.min().min()

        return X_numeric


    def calculate_specificity(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred, labels=[NEG_LABEL, POS_LABEL])
        if cm.shape != (2, 2):
            return 0.0
        tn, fp, fn, tp = cm.ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0


    # --- Nested CV Settings ---
    repeats = 100  # ⚡ set to 1000 for full experiment
    outer_folds = 10
    inner_folds = 10

    results = []

    # --- Main Nested CV Loop ---
    for rep in range(repeats):
        print(f"\n=== Repeat {rep + 1} / {repeats} ===")

        outer_cv = StratifiedKFold(
            n_splits=outer_folds,
            shuffle=True,
            random_state=rep
        )

        outer_acc = []
        outer_sens = []
        outer_spec = []
        outer_f1 = []
        outer_auc = []

        all_inner_means = []

        for fold, (train_idx_outer, val_idx_outer) in enumerate(outer_cv.split(X_raw, y_raw)):
            # Outer split
            X_train_outer_raw = X_raw.iloc[train_idx_outer].copy()
            y_train_outer = y_raw.iloc[train_idx_outer].copy()

            X_val_outer_raw = X_raw.iloc[val_idx_outer].copy()
            y_val_outer = y_raw.iloc[val_idx_outer].copy()

            # --- Inner CV: rank features ---
            inner_cv = StratifiedKFold(
                n_splits=inner_folds,
                shuffle=True,
                random_state=rep
            )

            feature_votes = []
            inner_acc = []

            for tr_in, va_in in inner_cv.split(X_train_outer_raw, y_train_outer):
                X_train_inner_raw = X_train_outer_raw.iloc[tr_in].copy()
                y_train_inner = y_train_outer.iloc[tr_in].copy()

                X_val_inner_raw = X_train_outer_raw.iloc[va_in].copy()
                y_val_inner = y_train_outer.iloc[va_in].copy()

                # numeric + impute + shift to non-negative
                X_train_inner = handle_missing_values(X_train_inner_raw)
                X_val_inner = handle_missing_values(X_val_inner_raw)

                X_train_inner_np = X_train_inner.to_numpy()
                if X_train_inner_np.shape[1] == 0:
                    raise ValueError("No numeric features after preprocessing!")

                # rank features using inner-train
                _, top_features = rank_information_gain(
                    X_train_inner_np, y_train_inner, top_k=10
                )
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

                model_in = MultinomialNB()
                model_in.fit(X_train_inner_sel, y_train_inner)
                y_pred_inner = model_in.predict(X_val_inner_sel)

                inner_acc.append(accuracy_score(y_val_inner, y_pred_inner))

            mean_inner = mean(inner_acc)
            all_inner_means.append(mean_inner)
            print(f"  Outer fold {fold + 1}: Mean inner accuracy = {mean_inner:.4f}")

            # --- Majority vote for top 10 features ---
            feature_counts = np.bincount(feature_votes)
            top10 = np.argsort(feature_counts)[::-1][:10]

            # --- Outer evaluation with selected features ---
            X_train_outer_num = handle_missing_values(X_train_outer_raw).to_numpy()
            X_val_outer_num = handle_missing_values(X_val_outer_raw).to_numpy()

            X_train_outer_final = pd.DataFrame(
                X_train_outer_num[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )
            X_val_outer_final = pd.DataFrame(
                X_val_outer_num[:, top10],
                columns=[f'Feature_{idx}' for idx in top10]
            )

            model_out = MultinomialNB()
            model_out.fit(X_train_outer_final, y_train_outer)

            y_pred_outer = model_out.predict(X_val_outer_final)
            pos_idx = list(model_out.classes_).index(POS_LABEL)
            y_prob_outer = model_out.predict_proba(X_val_outer_final)[:, pos_idx]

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

        # --- Store results for this repeat ---
        results.append({
            'Repeat': rep + 1,
            'Mean Inner Accuracy': mean(all_inner_means),
            'Outer CV Accuracy': mean(outer_acc),
            'Outer CV Sensitivity': mean(outer_sens),
            'Outer CV Specificity': mean(outer_spec),
            'Outer CV F1 Score': mean(outer_f1),
            'Outer CV AUC': mean(outer_auc),
        })

    # --- Save all results + histograms ---
    results_df = pd.DataFrame(results)
    excel_file = 'bank-full_entropy_info_gain_top10_nestedCV_innerAcc.xlsx'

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

        # Excel sheet names must be short enough
        worksheet = workbook.add_worksheet(metric[:25] + '_Hist')
        worksheet.insert_image('B2', img_path)

    writer.close()
    print(f'✅ All runs complete! Nested CV with inner accuracy. Results saved to {excel_file}')

library(pROC)
library(boot)

df <- read.csv('/Users/peter/Desktop/csv/XGB_prediction.csv', header = TRUE, na.strings = "")
str(df)
predictions <- df[df$Hypertension == 0, ]
# 定义计算指标的函数
calculate_metrics <- function(data, indices, metric_function, actual_column, pred_column) {
  sample_data <- data[indices, ]
  metric_value <- metric_function(sample_data[[actual_column]], sample_data[[pred_column]])
  return(metric_value)
}

# 定义各项指标的计算函数
calculate_accuracy <- function(Actual, predicted) {
  cm <- table(factor(predicted, levels = c(0, 1)), factor(Actual, levels = c(0, 1)))
  accuracy <- sum(diag(cm)) / sum(cm)
  return(accuracy)
}

calculate_sensitivity <- function(Actual, predicted) {
  cm <- table(factor(predicted, levels = c(0, 1)), factor(Actual, levels = c(0, 1)))
  sensitivity <- ifelse(sum(Actual == 1) > 0, cm["1", "1"] / sum(Actual == 1), 0)
  return(sensitivity)
}

calculate_specificity <- function(Actual, predicted) {
  cm <- table(factor(predicted, levels = c(0, 1)), factor(Actual, levels = c(0, 1)))
  specificity <- ifelse(sum(cm[, "0"]) > 0, cm["0", "0"] / sum(cm[, "0"]), 0)
  return(specificity)
}

calculate_ppv <- function(Actual, predicted) {
  cm <- table(factor(predicted, levels = c(0, 1)), factor(Actual, levels = c(0, 1)))
  ppv <- ifelse(sum(predicted == 1) > 0, cm["1", "1"] / sum(predicted == 1), 0)
  return(ppv)
}

calculate_npv <- function(Actual, predicted) {
  cm <- table(factor(predicted, levels = c(0, 1)), factor(Actual, levels = c(0, 1)))
  npv <- ifelse(sum(predicted == 0) > 0, cm["0", "0"] / sum(predicted == 0), 0)
  return(npv)
}

calculate_f1_score <- function(Actual, predicted) {
  cm <- table(factor(predicted, levels = c(0, 1)), factor(Actual, levels = c(0, 1)))
  precision <- ifelse(sum(predicted == 1) > 0, cm["1", "1"] / sum(predicted == 1), 0)
  recall <- ifelse(sum(Actual == 1) > 0, cm["1", "1"] / sum(Actual == 1), 0)
  f1_score <- ifelse((precision + recall) > 0, 2 * precision * recall / (precision + recall), 0)
  return(f1_score)
}

calculate_brier_score <- function(Actual, predicted) {
  brier_score <- mean((predicted - Actual)^2)
  return(brier_score)
}

calculate_auc <- function(Actual, predicted) {
  roc_obj <- roc(Actual, predicted)
  auc_value <- auc(roc_obj)
  return(auc_value)
}

# 定义所有指标的函数列表
metrics <- list(
  AUC = calculate_auc,
  Accuracy = calculate_accuracy,
  Sensitivity = calculate_sensitivity,
  Specificity = calculate_specificity,
  PPV = calculate_ppv,
  NPV = calculate_npv,
  F1_Score = calculate_f1_score,
  Brier_Score = calculate_brier_score
)

# 定义一个函数来执行bootstrap并计算置信区间
calculate_bootstrap_ci <- function(data, metric_function, actual_column, pred_column, R = 1000) {
  results <- boot(data, statistic = function(data, indices) {
    calculate_metrics(data, indices, metric_function, actual_column, pred_column)
  }, R = R)
  ci <- boot.ci(results, type = "bca")
  lower_ci <- ci$bca[4]
  upper_ci <- ci$bca[5]
  return(list(value = results$t0, ci = paste0("(", round(lower_ci, 3), "-", round(upper_ci, 3), ")")))
}

# 遍历每个指标和每个医生进行计算
set.seed(2024)
results_list <- lapply(names(metrics), function(metric_name) {
  metric_function <- metrics[[metric_name]]
  doctor_results <- lapply(2:2, function(col_index) {
    column_name <- colnames(predictions)[col_index]
    calculate_bootstrap_ci(predictions, metric_function, actual_column = "Actual", pred_column = column_name, R = 1000)
  })
  names(doctor_results) <- colnames(predictions)[2:2]
  return(doctor_results)
})

# 输出结果
names(results_list) <- names(metrics)
for (metric_name in names(results_list)) {
  cat(paste("\nMetric:", metric_name, "\n"))
  for (doctor_name in names(results_list[[metric_name]])) {
    result <- results_list[[metric_name]][[doctor_name]]
    cat(paste("Doctor:", doctor_name, "\n"))
    cat(paste("Value and CI:", round(result$value, 3), result$ci, "\n"))
    cat("\n")
  }
}

### MXN441 Assig 1
##---- Libraries Used ----
library(glmnet); library(pls);library(pROC);library(MASS);library(caret)
library(randomForest); library(lightgbm)

##---- Question 1 ----
data1 = read.csv('Regression-Training-Dataset.csv')
n = nrow(data1)
set.seed(2026)
index1 = sample(1:n, size=0.7*n)
train1 = data1[index1, ]
test1 = data1[-index1, ]

for(i in names(train1)){
  if(is.numeric(train1[[i]])){
    med = median(train1[[i]], na.rm=TRUE)
    train1[[i]][is.na(train1[[i]])] = med
    test1[[i]][is.na(test1[[i]])]  = med
  }
}
#---- a ----
colnames(data1)
model1_all=lm(Life.expectancy~Adult.Mortality+infant.deaths+Alcohol+
                percentage.expenditure+Hepatitis.B+Measles+BMI+under.five.deaths+
                Polio+Total.expenditure+Diphtheria+HIV.AIDS+GDP+Population+
                thinness..1.19.years+thinness.5.9.years+Income.composition.of.resources+
                Schooling+Country, data=train1)
summary(model1_all)
#---- b ----
model1_none=lm(Life.expectancy~1, data = train1)
# Forward Model
forward_model = step(model1_none, scope=formula(model1_all), direction = 'forward', trace=TRUE)
summary(forward_model)
# Backward Model
backward_model = step(model1_all, direction = 'backward', trace=TRUE)
summary(backward_model)

#---- c ----
x_c = model.matrix(Life.expectancy~.,data=train1)[,-1]
y_c = train1$Life.expectancy

set.seed(2026)
cv_ridge = cv.glmnet(x_c, y_c, alpha=0, nfolds=10) # chose k=10 as generally balances bias and variance
ridge_lambda = cv_ridge$lambda.min; ridge_lambda  #0.6772954
ridge_model = glmnet(x_c, y_c, alpha=0, lambda = ridge_lambda)

set.seed(2026)
cv_lasso = cv.glmnet(x_c, y_c, alpha=1, nfolds=10) # chose k=10 as generally balances bias and variance
lasso_lambda = cv_lasso$lambda.min; lasso_lambda  #0.001298992
lasso_model = glmnet(x_c, y_c, alpha=1, lambda=lasso_lambda)

coef_lasso = coef(cv_lasso, s='lambda.min')
coef_lasso

par(mfrow = c(1, 2))
plot(log(cv_ridge$lambda), cv_ridge$cvm, type='l', xlab='Log-Lambda', ylab='CV Error', main = 'Ridge: CV-Error vs Lambda')
abline(v = log(cv_ridge$lambda.min), col = "black", lty = 2, lwd = 2)
abline(v = log(cv_ridge$lambda.1se), col = "blue", lty = 4, lwd = 2)
legend('topleft', legend = c('lambda min', 'lambda 1se'), col = c('black', 'blue'), lty = c(2, 4), lwd=2)

plot(log(cv_lasso$lambda), cv_lasso$cvm, type='l', xlab='Log-Lambda', ylab='CV Error', main = 'Lasso: CV-Error vs Lambda')
abline(v = log(cv_lasso$lambda.min), col = "black", lty = 2, lwd = 2)
abline(v = log(cv_lasso$lambda.1se), col = "blue", lty = 4, lwd = 2)
legend('topleft', legend = c('lambda min', 'lambda 1se'), col = c('black', 'blue'), lty = c(2, 4), lwd=2)

rmse = function(actual, predicted){
  sqrt(mean((actual - predicted)^2))
}

# Ridge
x_test1 = model.matrix(Life.expectancy~.,test1)[,-1]
y_test1 = test1$Life.expectancy

set.seed(2026)
pred_ridge = predict(ridge_model, newx=x_test1)
rmse_ridge = rmse(y_test1, pred_ridge)
rmse_ridge
# Lasso
set.seed(2026)
pred_lasso = predict(lasso_model, newx=x_test1)
rmse_lasso = rmse(y_test1, pred_lasso)
rmse_lasso
#---- d ----
pcr_model = pcr(Life.expectancy~ ., data = train1, scale=TRUE, validation = 'CV')
summary(pcr_model)
validationplot(pcr_model, val.type='MSEP')
MSEP(pcr_model)
# 8 is the best
pcr_8_model = pcr(Life.expectancy~ ., data = train1, scale=TRUE, validation = 'CV', ncomp=8)
summary(pcr_8_model)

#---- e ----
# Full
set.seed(2026)
pred_full = predict(model1_all, newdata=test1)
rmse_full = rmse(test1$Life.expectancy, pred_full)
# Forward
set.seed(2026)
pred_forward = predict(forward_model, newdata=test1)
rmse_forward = rmse(test1$Life.expectancy, pred_forward)
# Backward
set.seed(2026)
pred_backward = predict(backward_model, newdata=test1)
rmse_backward = rmse(test1$Life.expectancy, pred_backward)

# PCR
set.seed(2026)
pred_pcr = predict(pcr_8_model, newdata=test1)
rmse_pcr = rmse(test1$Life.expectancy, pred_pcr)

model_summary = data.frame(Model = c('Full', 'Forward', 'Backward', 'Ridge', 'Lasso', 'PCR'),
                       RMSE=c(rmse_full, rmse_forward, rmse_backward, rmse_ridge, rmse_lasso, rmse_pcr))
model_summary
#---- f ----

data1_train = read.csv('Regression-Training-Dataset.csv')
data1_test = readxl::read_xlsx('Regression-Test-Dataset.xlsx')
for(i in names(data1_train)){
  if(is.numeric(data1_train[[i]])){
    med = median(data1_train[[i]], na.rm = TRUE)
    data1_train[[i]][is.na(data1_train[[i]])] = med
    
    if(i %in% names(data1_test)){
      data1_test[[i]][is.na(data1_test[[i]])] = med
    }
  }
}

x1_train_fin = model.matrix(Life.expectancy ~ ., data=data1_train)[, -1]
y1_train_fin = data1_train$Life.expectancy
x1_test = model.matrix(~ ., data=data1_test)[, -1]
set.seed(2026)
cv_lasso_fin = cv.glmnet(x1_train_fin, y1_train_fin, alpha=1, nfolds=10)
lasso_lambda_fin = cv_lasso_fin$lambda.min
lasso_model_fin = glmnet(x1_train_fin, y1_train_fin, alpha=1, lambda = lasso_lambda_fin)
set.seed(2026)
pred1_fin = as.vector(predict(lasso_model_fin, newx=x1_test))
write.csv(data.frame(Life.expectancy = pred1_fin), 'Hunter Jones Regression Predictions.csv', 
          row.names=FALSE)
saveRDS(lasso_model_fin, file='Hunter Jones Lasso Model.rds')


##---- Question 2 ----

data2 = read.csv('Classification-Training-Daatset.csv')
n2 = nrow(data2)
set.seed(2026)
index2 = sample(1:n2, size=0.7*n2)
train2 = data2[index2, ]
test2  = data2[-index2, ]

for(i in names(train2)){
  if(is.numeric(train2[[i]])){
    med = median(train2[[i]], na.rm=TRUE)
    train2[[i]][is.na(train2[[i]])] = med
    test2[[i]][is.na(test2[[i]])]  = med
  }
}

train2$Outcome = factor(train2$Outcome, levels = c(0,1), labels = c("No","Yes"))
test2$Outcome  = factor(test2$Outcome,  levels = c(0,1), labels = c("No","Yes"))

cor(train2[, names(train2) != "Outcome"], 
    as.numeric(train2$Outcome) - 1)
intersect(rownames(train2), rownames(test2))
# no intersection between test and train, and no highly correlated variables
#---- a -----
model2a_logist = glm(Outcome~ ., data=train2, family = binomial)
set.seed(2026)
prob_logist = predict(model2a_logist, newdata=test2, type = 'response')
pred_logist = ifelse(prob_logist>0.5, 'Yes', 'No')
pred_logist = factor(pred_logist, levels = c('No', 'Yes'))
summary(model2a_logist)


model2a_LDA = lda(Outcome ~ ., data=train2)
set.seed(2026)
pred_lda = predict(model2a_LDA, newdata=test2)$class
model2a_LDA$scaling
set.seed(2026)
prob_lda = predict(model2a_LDA, newdata = test2)$posterior[,'Yes']
#---- b ----
# SVM
ctrl_svm = trainControl(method = 'cv', number=10, classProbs = TRUE, summaryFunction = twoClassSummary)
grid_svm = expand.grid(sigma = c (0.001, 0.01, 0.1), C = c(0.1, 1, 10))
model2b_svm = train(Outcome ~ ., data = train2, method='svmRadial', metric='ROC',
                  trControl = ctrl_svm, tuneGrid = grid_svm)
model2b_svm$bestTune
max(model2b_svm$results$ROC)
set.seed(2026)
prob_svm = predict(model2b_svm, newdata = test2, type = 'prob')[, 'Yes']
set.seed(2026)
pred_svm = predict(model2b_svm, newdata = test2)
mean(pred_svm == test2$Outcome)
table(Predicted = pred_svm, Actual = test2$Outcome)
roc_svm = roc(test2$Outcome, prob_svm, levels = c("No", "Yes"))
auc(roc_svm)

# Random Forest
ntree_vals = c(100, 300, 500)
set.seed(2026)
folds_rf = createFolds(train2$Outcome,  k=10)
cv_results_rf = data.frame(ntree = ntree_vals, AUC = NA)
set.seed(2026)
for (i in seq_along(ntree_vals)){
  auc_vals = c()
  for (fold in folds_rf){
    train_fold = train2[-fold, ]
    val_fold = train2[fold, ]
    model_RF = randomForest(Outcome ~., data = train_fold, ntree = ntree_vals[i])
    prob = predict(model_RF, val_fold, type = 'prob')[,'Yes']
    auc_vals = c(auc_vals, suppressMessages(auc(roc(val_fold$Outcome, prob))))
  }
  cv_results_rf$AUC[i]=mean(auc_vals)
}
plot(cv_results_rf$ntree, cv_results_rf$AUC, type = 'b',
     xlab = "Number of Trees", ylab="CV AUC", main = 'RF: CV AUC vs No. Trees')
best_ntree = cv_results_rf$ntree[which.max(cv_results_rf$AUC)]
best_ntree
model2b_RandFor = randomForest(Outcome ~., data=train2, ntree = best_ntree)
set.seed(2026)
pred_RandFor = predict(model2b_RandFor, newdata = test2)
set.seed(2026)
prob_RandFor = predict(model2b_RandFor, newdata = test2, type='prob')[, 'Yes']
mean(pred_RandFor == test2$Outcome)
table(Predicted = pred_RandFor, Actual = test2$Outcome)
roc_RandFor = roc(test2$Outcome, prob_RandFor, levels = c("No", "Yes"))
auc(roc_RandFor)

# LightGBM

y_train2b = ifelse(train2$Outcome == "Yes", 1, 0)
y_test2b  = ifelse(test2$Outcome == "Yes", 1, 0)
x_train2b = as.matrix(train2[, names(train2)!='Outcome'])
x_test2b = as.matrix(test2[, names(test2)!='Outcome'])

grid_lgbm = expand.grid(min_data_in_leaf = c(5, 10, 20), num_leaves = c(15, 31, 50))

cv_result_lgbm = data.frame(min_data_in_leaf = grid_lgbm$min_data_in_leaf,
                            num_leaves = grid_lgbm$num_leaves, CV_AUC = NA)
best_iters  = numeric(nrow(grid_lgbm))
for (i in 1:nrow(grid_lgbm)){
  params = list(objective = 'binary', metric = 'auc', min_data_in_leaf = grid_lgbm$min_data_in_leaf[i],
                num_leaves = grid_lgbm$num_leaves[i], feature_pre_filter = FALSE)
  dtrain = lgb.Dataset(data = x_train2b, label = y_train2b)
  set.seed(2026)
  cv_model=lgb.cv(params = params, data=dtrain, nrounds=50, nfold=10, stratified = TRUE, verbose = -1,
                  early_stopping_rounds = 10)
  cv_result_lgbm$CV_AUC[i]=max(unlist(cv_model$record_evals$valid$auc$eval))
  best_iters[i] = cv_model$best_iter
}

best_row_lgbm = which.max(cv_result_lgbm$CV_AUC)
best_row_lgbm
best_params_lgbm = cv_result_lgbm[best_row_lgbm, ]
best_params_lgbm
best_iter_lgbm = best_iters[best_row_lgbm]
best_iter_lgbm

final_params_lgbm = list(
  objective = "binary",
  metric = "auc",
  min_data_in_leaf = best_params_lgbm$min_data_in_leaf,
  num_leaves = best_params_lgbm$num_leaves,
  feature_pre_filter = FALSE
)


gbm_train = lgb.Dataset(data = x_train2b, label = y_train2b)

set.seed(2026)
model2b_LGBM = lgb.train(
  params = final_params_lgbm,
  data = gbm_train,
  nrounds = best_iter_lgbm,
  verbose = -1
)

set.seed(2026)
prob_LGBM = predict(model2b_LGBM, x_test2b)
pred_LGBM = factor(ifelse(prob_LGBM > 0.5, "Yes", "No"), levels = c("No","Yes"))
mean(pred_LGBM == test2$Outcome)

roc_lgbm = roc(test2$Outcome, prob_LGBM, levels = c("No","Yes"))
auc(roc_lgbm)
#---- c ----

metrics_func = function(pred, actual){
  cm = table(Pred=pred, Actual = actual)
  TP = cm["Yes","Yes"]
  TN = cm["No","No"]
  FP = cm["Yes","No"]
  FN = cm["No","Yes"]
  accuracy = (TP+TN)/sum(cm)
  precision = TP/(TP+FP)
  recall = TP/(TP+FN)
  f1 = (2*precision*recall)/(precision+recall)
  return(c(Accuracy = accuracy, Precision = precision, Recall=recall, F1=f1))
}

test_LGBM = factor(y_test2b, levels = c(0,1), labels = c("No","Yes"))
summary_table = rbind(
  Logistic = metrics_func(pred_logist, test2$Outcome),
  LDA = metrics_func(pred_lda, test2$Outcome),
  SVM = metrics_func(pred_svm, test2$Outcome),
  RF = metrics_func(pred_RandFor, test2$Outcome),
  LightGBM = metrics_func(pred_LGBM, test_LGBM)
)

round(summary_table, 4)

roc_logist = roc(test2$Outcome, prob_logist, levels = c("No", "Yes"))
roc_lda = roc(test2$Outcome, prob_lda, levels = c("No", "Yes"))


AUC_models2 = data.frame(
  Model = c('Logistic', 'LDA', 'SVM', 'RandFor', 'LightGBM'),
  AUC = c(auc(roc_logist), auc(roc_lda), auc(roc_svm), auc(roc_RandFor), auc(roc_lgbm))
)

par(mfrow = c(1, 1))
plot(roc_logist, col='red', lwd=2, main='ROC Curves')

plot(roc_lda, col='green', lwd=2, add=TRUE)
plot(roc_svm, col='blue', lwd=2, add=TRUE)
plot(roc_RandFor, col='orange', lwd=2, add=TRUE)
plot(roc_lgbm, col='purple', lwd=2, add=TRUE)

legend("bottomright",
       legend = c(
         paste("Logistic (AUC =", round(auc(roc_logist), 3), ")"),
         paste("LDA (AUC =", round(auc(roc_lda), 3), ")"),
         paste("SVM (AUC =", round(auc(roc_svm), 3), ")"),
         paste("RF (AUC =", round(auc(roc_RandFor), 3), ")"),
         paste("LightGBM (AUC =", round(auc(roc_lgbm), 3), ")")
       ),
       col = c("red", "green", "blue", "orange", "purple"),
       lwd = 2
)
AUC_models2
#---- d ----

data2_train = read.csv('Classification-Training-Daatset.csv')
data2_test  = readxl::read_xlsx('Classification-Test-dataset-.xlsx')

for (i in names(data2_train)) {
  if (i != "Outcome" && is.numeric(data2_train[[i]])) {
    med = median(data2_train[[i]], na.rm = TRUE)
    data2_train[[i]][is.na(data2_train[[i]])] = med
    
    if (i %in% names(data2_test)) {
      data2_test[[i]][is.na(data2_test[[i]])] = med
    }
  }
}

x2_train_fin = as.matrix(data2_train[, names(data2_train) != "Outcome"])
y2_train_fin = data2_train$Outcome

x2_test_fin  = as.matrix(data2_test)

gbm_train_fin = lgb.Dataset(data = x2_train_fin, label = y2_train_fin)

fin_params = list(
  objective = "binary",
  metric = "auc",
  min_data_in_leaf = best_params_lgbm$min_data_in_leaf,
  num_leaves = best_params_lgbm$num_leaves
)

set.seed(2026)
lgbm_model_fin = lgb.train(
  params = fin_params,
  data = gbm_train_fin,
  nrounds = best_iter_lgbm,
  verbose = -1
)

prob2_fin = predict(lgbm_model_fin, x2_test_fin)

pred2_fin = ifelse(prob2_fin > 0.5, 1, 0)

write.csv(
  data.frame(Outcome = pred2_fin),
  "Hunter Jones Classification Predictions.csv",
  row.names = FALSE
)

saveRDS(lgbm_model_fin, file = "Hunter Jones LightGBM Model.rds")

library(vroom)
library(tidymodels)
library(tidyverse)
library(kknn) # Required engine for KNN

# 1. Import Data
test <- vroom('./test.csv')
train <- vroom('./train.csv') %>%
  mutate(Cover_Type = as.factor(Cover_Type))

# 2. Recipe - CRITICAL CHANGE HERE
knn_recipe <- recipe(Cover_Type ~ ., data = train) %>%
  step_rm(Id) %>% 
  # Feature Engineering (Keep these if you want, but simple is often better for KNN initially)
  step_mutate(
    Dist_To_Hydrology = sqrt(Horizontal_Distance_To_Hydrology^2 + Vertical_Distance_To_Hydrology^2),
    Hydro_Elevation = Elevation - Vertical_Distance_To_Hydrology,
    Elev_Plus_Vert_Hydro = Elevation + Vertical_Distance_To_Hydrology,
    Hydro_Plus_Fire = Horizontal_Distance_To_Hydrology + Horizontal_Distance_To_Fire_Points,
    Hydro_Plus_Road = Horizontal_Distance_To_Hydrology + Horizontal_Distance_To_Roadways,
    Fire_Plus_Road = Horizontal_Distance_To_Fire_Points + Horizontal_Distance_To_Roadways
  ) %>%
  # -----------------------------------------------------------------------
# MANDATORY FOR KNN: Normalize all numeric predictors to mean 0, sd 1.
# Without this, "Elevation" dominates the distance calculation.
# -----------------------------------------------------------------------
step_zv(all_predictors()) %>% # Remove zero-variance variables BEFORE normalization to avoid NaNs
  step_normalize(all_numeric_predictors()) 

# 3. Model Specification
knn_spec <- nearest_neighbor(
  neighbors = tune() # We will tune 'k'
) %>%
  set_engine("kknn") %>%
  set_mode("classification")

# 4. Workflow
knn_workflow <- workflow() %>%
  add_recipe(knn_recipe) %>%
  add_model(knn_spec)

# 5. Grid for Tuning
# We usually check odd numbers for K to avoid ties
knn_grid <- grid_regular(neighbors(), levels = 10)

# 6. Run Tuning
# Note: KNN can be slow on large datasets because it calculates distance to ALL points
print("Starting KNN tuning...")
knn_tune <- tune_grid(
  knn_workflow,
  resamples = vfold_cv(train, v = 5, strata = Cover_Type),
  grid = knn_grid,
  control = control_grid(save_pred = TRUE, verbose = TRUE)
)

# 7. Select and Finalize
best_knn <- select_best(knn_tune, metric = "accuracy")
final_knn <- finalize_workflow(knn_workflow, best_knn)

# 8. Fit and Predict
final_fit <- fit(final_knn, data = train)
predictions <- predict(final_fit, new_data = test)

best_acc <- show_best(knn_tune, metric = "accuracy", n = 1) %>%
  pull(mean)

best_acc #.8346561

# 9. Submission
submission <- bind_cols(
  test %>% select(Id),
  predictions
) %>%
  rename(Cover_Type = .pred_class)

vroom_write(submission, "submissionKNN.csv", delim = ",")
#libraries
library(vroom)
library(tidymodels)
library(tidyverse)
library(dplyr)
library(doParallel)

cl <- makePSOCKcluster(10)
registerDoParallel(cl)

#importing data
test <- vroom('./test.csv')
train <- vroom('./train.csv') %>%
  mutate(Cover_Type = as.factor(Cover_Type))

#recipe
recipe <- recipe(Cover_Type~., data = train) %>%
  step_rm('Id','Soil_Type15','Soil_Type7') %>% 
  step_mutate(total_distance = sqrt(Vertical_Distance_To_Hydrology^2 + 
                                      Horizontal_Distance_To_Hydrology^2)) %>% 
  step_mutate(Elevation_Plus_Vertical_Hydrology = Elevation + 
                Vertical_Distance_To_Hydrology) %>% 
  step_mutate(Hydrology_Plus_Fire_Points = Horizontal_Distance_To_Fire_Points + 
                Horizontal_Distance_To_Hydrology) %>% 
  step_mutate(Hydrology_Plus_Roadways = Horizontal_Distance_To_Roadways + 
                Horizontal_Distance_To_Hydrology) %>% 
  step_mutate(Fire_Points_Plus_Roadways = Horizontal_Distance_To_Roadways + 
                Horizontal_Distance_To_Fire_Points) %>% 
  step_zv(all_predictors())

#model
rf_tune_spec <- rand_forest(
  mtry = tune(),
  min_n = tune(),
  trees = 1000
) %>% 
  set_engine("ranger", num.threads = 1) %>% # This is still correct
  set_mode("classification")

rf_tune_workflow <- workflow() %>% 
  add_recipe(recipe) %>% 
  add_model(rf_tune_spec)

#cross validation
data_folds <- vfold_cv(train, v = 10, strata = Cover_Type)

#Tuning grid
rf_grid <- grid_regular(
  mtry(range = c(5, 25)),
  min_n(range = c(2, 15)),
  levels = 3
)

#Run the tuning process
tune_results <- rf_tune_workflow %>%
  tune_grid(
    resamples = data_folds,
    grid = rf_grid,
    metrics = metric_set(accuracy),
    # FIX: Explicitly tell tune_grid to parallelize over the resamples
    control = control_grid(parallel_over = "resamples") 
  )

# See the results
collect_metrics(tune_results)

# Select the single best set of parameters
best_params <- tune_results %>%
  select_best(metric = "accuracy")

# Finalize your *workflow* with these best parameters
final_rf_workflow <- rf_tune_workflow %>%
  finalize_workflow(best_params)

#fit final model
final_rf_fit <- final_rf_workflow %>%
  fit(data = train)

#predictions
predictions <- predict(final_rf_fit, new_data = test)

#file submission
submission <- bind_cols(
  test %>% select(Id),
  predictions
) %>%
  rename(Cover_Type = .pred_class)

vroom_write(submission, "submissionRF.csv", delim = ",")

# Stop the cluster
stopCluster(cl)
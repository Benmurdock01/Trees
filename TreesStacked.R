library(vroom)
library(tidymodels)
library(tidyverse)
library(xgboost)
library(ranger)
library(stacks) 
library(doParallel) 

test <- vroom('./test.csv')
train <- vroom('./train.csv') %>% 
  mutate(Cover_Type = as.factor(Cover_Type))

#shared between models
folds <- vfold_cv(train, v = 5, strata = Cover_Type)
ctrl_grid <- control_stack_grid()
ctrl_res <- control_stack_resamples()

#MODEL #1 - RANDOM FOREST
# Recipe
rf_recipe <- recipe(Cover_Type ~ ., data = train) %>%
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
  step_mutate(Hydro_Elevation = Elevation - Vertical_Distance_To_Hydrology) %>% 
  step_zv(all_predictors())

#Spec
rf_spec <- rand_forest(mtry = 9, min_n = 2, trees = 1000) %>% 
  set_engine("ranger") %>% 
  set_mode("classification")

#Workflow
rf_workflow <- workflow() %>% 
  add_recipe(rf_recipe) %>% 
  add_model(rf_spec)

#Tuning
rf_res <- fit_resamples(
  rf_workflow,
  resamples = folds,
  metrics = metric_set(accuracy, roc_auc),
  control = ctrl_res 
)

#MODEL #2 XBG
# Recipe
xgb_recipe <- recipe(Cover_Type ~ ., data = train) %>%
  step_rm(Id) %>% 
  step_mutate(
    Dist_To_Hydrology = sqrt(Horizontal_Distance_To_Hydrology^2 + Vertical_Distance_To_Hydrology^2),
    Hydro_Elevation = Elevation - Vertical_Distance_To_Hydrology,
    Elev_Plus_Vert_Hydro = Elevation + Vertical_Distance_To_Hydrology,
    Hydro_Plus_Fire = Horizontal_Distance_To_Hydrology + Horizontal_Distance_To_Fire_Points,
    Hydro_Plus_Road = Horizontal_Distance_To_Hydrology + Horizontal_Distance_To_Roadways,
    Fire_Plus_Road = Horizontal_Distance_To_Fire_Points + Horizontal_Distance_To_Roadways
  ) %>%
  step_zv(all_predictors()) 

# Spec
xgb_spec <- boost_tree(
  trees = 1000,
  tree_depth = tune(),
  min_n = tune(),
  loss_reduction = tune(),
  sample_size = tune(),
  mtry = tune(),
  learn_rate = tune()
) %>%
  set_engine("xgboost") %>%
  set_mode("classification")

# Workflow
xgb_workflow <- workflow() %>%
  add_recipe(xgb_recipe) %>%
  add_model(xgb_spec)

# Grid
xgb_grid <- grid_latin_hypercube(
  tree_depth(),
  min_n(),
  loss_reduction(),
  sample_size = sample_prop(),
  finalize(mtry(), train),
  learn_rate(),
  size = 10
)

#Tuning
xgb_res <- tune_grid(
  xgb_workflow,
  resamples = folds,
  grid = xgb_grid,
  metrics = metric_set(accuracy, roc_auc),
  control = ctrl_grid 
)

#STACKING THE MODELS

#Initiate
forest_stack <- stacks() %>%
  add_candidates(rf_res) %>%
  add_candidates(xgb_res)

#mix predictions
forest_stack_blend <- forest_stack %>%
  blend_predictions() 

#Fiting
forest_stack_fit <- forest_stack_blend %>%
  fit_members()


#PREDICTING
predictions <- predict(forest_stack_fit, new_data = test)

submission <- bind_cols(
  test %>% select(Id),
  predictions
) %>%
  rename(Cover_Type = .pred_class)

vroom_write(submission, "submission_stack.csv", delim = ",")

stopCluster(cl)
print("Done!")
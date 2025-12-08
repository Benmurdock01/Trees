library(vroom)
library(tidymodels)
library(tidyverse)
library(xgboost)
library(doParallel) # Essential for tuning speed

# 0. Parallel Processing Setup
# This will use all available cores to speed up the tuning process
all_cores <- parallel::detectCores(logical = FALSE)
cl <- makePSOCKcluster(all_cores)
registerDoParallel(cl)

# 1. Import Data
test <- vroom('./test.csv')
train <- vroom('./train.csv') %>%
  mutate(Cover_Type = as.factor(Cover_Type))

sapply(train_data, class) #all are numeric
plot_histogram(train_data) # some very skewed variables

ggplot(train, aes(x = Cover_Type, fill = Cover_Type)) +
  geom_bar() +
  labs(title = "Distribution of Forest Cover Types", y = "Count") +
  theme_minimal() +
  theme(legend.position = "none")

ggplot(train, aes(x = Cover_Type, y = Elevation, fill = Cover_Type)) +
  geom_boxplot() +
  labs(title = "Elevation by Cover Type", y = "Elevation (meters)") +
  theme_minimal() +
  theme(legend.position = "none")

ggplot(train, aes(x = Elevation, fill = Cover_Type)) +
  geom_density(alpha = 0.6) +
  labs(title = "Elevation Density by Class") +
  theme_minimal()

# 2. Recipe
xgb_recipe <- recipe(Cover_Type ~ ., data = train) %>%
  step_rm(Id) %>% 
  # Feature Engineering
  step_mutate(
    Dist_To_Hydrology = sqrt(Horizontal_Distance_To_Hydrology^2 + Vertical_Distance_To_Hydrology^2),
    Hydro_Elevation = Elevation - Vertical_Distance_To_Hydrology,
    Elev_Plus_Vert_Hydro = Elevation + Vertical_Distance_To_Hydrology,
    Hydro_Plus_Fire = Horizontal_Distance_To_Hydrology + Horizontal_Distance_To_Fire_Points,
    Hydro_Plus_Road = Horizontal_Distance_To_Hydrology + Horizontal_Distance_To_Roadways,
    Fire_Plus_Road = Horizontal_Distance_To_Fire_Points + Horizontal_Distance_To_Roadways
  ) %>%
  step_zv(all_predictors()) 

# 3. Model Specification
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

# 4. Workflow
xgb_workflow <- workflow() %>%
  add_recipe(xgb_recipe) %>%
  add_model(xgb_spec)

# 5. Define the Grid
# This was missing in your snippet. 
# grid_latin_hypercube is often more efficient than grid_regular for high-dim tuning
xgb_grid <- grid_latin_hypercube(
  tree_depth(),
  min_n(),
  loss_reduction(),
  sample_size = sample_prop(),
  finalize(mtry(), train),
  learn_rate(),
  size = 20
)

# 6. Run the Tuning
print("Starting tuning...")
xgb_tune <- tune_grid(
  xgb_workflow,
  resamples = vfold_cv(train, v = 5, strata = Cover_Type),
  grid = xgb_grid,
  control = control_grid(save_pred = TRUE, verbose = TRUE)
)

# 7. Select Best Model
best_xgb <- select_best(xgb_tune, metric = "accuracy")
print(best_xgb)

# 8. Finalize Workflow
final_xgb <- finalize_workflow(xgb_workflow, best_xgb)

# 9. Final Fit & Prediction
final_fit <- fit(final_xgb, data = train)

predictions <- predict(final_fit, new_data = test)

xgb_acc <- show_best(xgb_tune, metric = "accuracy", n = 1) %>%
  pull(mean)

xgb_acc #.8765212

# 10. Submission File
submission <- bind_cols(
  test %>% select(Id),
  predictions
) %>%
  rename(Cover_Type = .pred_class)

vroom_write(submission, "submissionXGB.csv", delim = ",")

# Stop the cluster
stopCluster(cl)
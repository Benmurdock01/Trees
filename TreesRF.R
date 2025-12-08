#libraries
library(vroom)
library(tidymodels)
library(tidyverse)
library(dplyr)

#importing data
test <- vroom('./test.csv')
train <- vroom('./train.csv') %>% 
  mutate(Cover_Type = as.factor(Cover_Type))

#EDA


recipe <- recipe(Cover_Type ~ ., data = train) %>%
  step_rm(Id) %>% 
  step_mutate(
    Northness = cos(Aspect * pi / 180),
    Eastness  = sin(Aspect * pi / 180)
  ) %>%
  step_mutate(
    Dist_To_Hydrology = sqrt(Horizontal_Distance_To_Hydrology^2 + Vertical_Distance_To_Hydrology^2),
    #angle/steepness to water
    Slope_To_Hydrology = atan(Vertical_Distance_To_Hydrology / (Horizontal_Distance_To_Hydrology + 0.001))
  ) %>%
  
  #Sunlight/Hillshade
  step_mutate(
    Hillshade_Mean = (Hillshade_9am + Hillshade_Noon + Hillshade_3pm) / 3,
    Hillshade_Diff_9am_3pm = Hillshade_9am - Hillshade_3pm
  ) %>%
  step_mutate(
    Hydro_Elevation      = Elevation - Vertical_Distance_To_Hydrology,
    Elev_Plus_Vert_Hydro = Elevation + Vertical_Distance_To_Hydrology,
    Hydro_Plus_Fire      = Horizontal_Distance_To_Hydrology + Horizontal_Distance_To_Fire_Points,
    Hydro_Plus_Road      = Horizontal_Distance_To_Hydrology + Horizontal_Distance_To_Roadways,
    Fire_Plus_Road       = Horizontal_Distance_To_Fire_Points + Horizontal_Distance_To_Roadways
  ) %>%
  step_zv(all_predictors())

#model
rf <- rand_forest(mtry = 9,
                  min_n = 2,
                  trees = 1000) %>% 
  set_engine("ranger") %>% 
  set_mode("classification")

rf_workflow <- workflow() %>% 
  add_recipe(recipe) %>% 
  add_model(rf)

#cross validation
data_folds <- vfold_cv(train, v = 15, strata = Cover_Type)

cv_results <- rf_workflow %>%
  fit_resamples(
    resamples = data_folds
  )

#fit model
rf_fit <- rf_workflow %>%
  fit(data = train)

#predictions
predictions <- predict(rf_fit, new_data = test)

rf_acc <- collect_metrics(cv_results) %>%
  filter(.metric == "accuracy") %>%
  pull(mean)

rf_acc #.8899471

#file submission
submission <- bind_cols(
  test %>% select(Id),
  predictions
) %>%
  rename(Cover_Type = .pred_class)

vroom_write(submission, "submissionRF.csv", delim = ",")
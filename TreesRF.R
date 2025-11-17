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
# summary(train)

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

# Added: View the CV results
collect_metrics(cv_results)

#fit model
rf_fit <- rf_workflow %>%
  fit(data = train)

#predictions
predictions <- predict(rf_fit, new_data = test)

#file submission
submission <- bind_cols(
  test %>% select(Id),
  predictions
) %>%
  rename(Cover_Type = .pred_class)

vroom_write(submission, "submissionRF.csv", delim = ",")
If you want to continue training based on the previous one, need to include the following in the configuration file
```
resume = True 
load_from = 'PATH/TO/file.pth' 
```

Meanwhile, if the previous training end at 200 epochs, you may need to increase the training epoch >200 to continue

For example 
```
train_cfg = dict(max_epochs=400, val_interval=5)
```
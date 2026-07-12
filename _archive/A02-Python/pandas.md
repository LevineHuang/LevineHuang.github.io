Numpy参数设置

```python
# Make numpy values easier to read.
np.set_printoptions(precision=3, suppress=True)
```



Pandas参数设置

```python
import pandas as pd
pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 100)
```

[Applying pandas qcut bins to new data](https://stackoverflow.com/questions/37906210/applying-pandas-qcut-bins-to-new-data)

```python


```





groupby之后获取组名或某一组的数据

```python
orders_grp = orders.groupby("user_id")
grp1 = orders_grp.get_group(1001)

orders_grp.groups
```



loc, iloc，[]的区别	



https://blog.csdn.net/Xw_Classmate/article/details/51333646





```python
def convert_columns(df):
    """Convert pandas data types for memory reduction."""
  for col in df.columns:
    col_type = df[col].dtype
    col_items = df[col].count()
    col_unique_itmes = df[col].nunique()
    if (col_type == 'object') and (col_unique_itmes < col_items):
            df[col] = df[col].astype('category')
    if (col_type == 'int64'):
            df[col] = df[col].astype('int32')
    if (col_type == 'float64'):
            df[col] = df[col].astype('float32')
  return df
```
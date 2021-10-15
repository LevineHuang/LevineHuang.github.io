#### Python中的对象浅拷贝问题



⚠️：对象即使是作为参数传入函数，在函数内部进行了对象内容的修改，也会影响全局范围该对象的取值。

object.copy()



package源配置

http://repos.jd.com/



#### argparse中action的可选参数store_true的作用

```python
# test.py
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_action", action='store_true')

    args = parser.parse_args()
    action_val = args.test_action

    print(action_val)
```

以上面的代码为例，若触发 test_action，则为 True， 否则为 False：

```sh
$ python test.py，输出为 False
$ python test.py --test_action，输出为 True
```

若在上面的代码中加入default，设为 False 时:

```sh
parser.add_argument("--test_action", default='False', action='store_true')
```

则：

```sh
$ python test.py，输出为 False
$ python test.py --test_action，输出为 True
```



`default` 设为 `True` 时：

```sh
parser.add_argument("--test_action", default='True', action='store_true')
```

则：

```sh
$ python test.py，输出为 True
$ python test.py --test_action，输出为 True
```



#### list 排序

```python
a = sorted(a, key=lambda x: x.modified, reverse=True)
```


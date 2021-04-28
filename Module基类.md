**GraphLearn**当前的模型层接口提供了以**TensorFlow**为backend的实现。接口按照典型的开发流程大致分成了特征层、算法层、应用层以及训练层，可以根据需要直接 `import` 对应模块的接口。除训练层以外，其他层接口均继承自 `Module` 基类。其定义如下。

```python
class Module(object):
  """ Base class for all neural network modules.

  Your models should inherit from this and implement the `forward()` function.
  Modules can also contain other Modules, allowing to nest them in a tree
  structure.
  
  import graphlearn.python.nn.tfm as tfm

  class GCN(tfm.Module):
    def __init__(self, layers, active_fn):
      super(GCN, self).__init__()
      self.conv1 = tfm.GCNLayer(layers[0])
      self.conv2 = tfm.GCNLayer(layers[1])
      self.act_fn = active_fn

    def forward(self, x, graph):
      x = self.act_fn(self.conv1(x, graph))
      return self.act_fn(self.conv2(x, graph))
  """

  def __init__(self):
    pass

  def __call__(self, *args):
    return self.forward(*args)

  def forward(self, *args):
    raise NotImplementedError
```

`Module` 类接口比较简单，只需要其继承者实现 `forward(*args)` 接口即可，接口接受参数的个数也是不固定的。 `Module` 可以嵌套使用，即某个 `Module` 的实现引用其他 `Module` 。接口的统一，会降低代码阅读上的复杂度和协作开发的成本。此外，也方便后续引入分布式、模型编译的支持。例如，在分布式情况下，把`Module` Tree的某个子分枝放到指定的Device上，只需要为 `Module` 扩展一个类似 `to(self, device)` 的接口，每个子 `Module` 实现即可。

出于上述考虑，当有自研算法的需求、需要扩展模型层接口时，使新接口继承自 `Module` 是我们推荐的方式，以便后续在框架层的优化能最大程度被复用到。

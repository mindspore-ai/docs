# Class Allocator

\#include &lt;[allocator.h](https://atomgit.com/mindspore/mindspore-lite/blob/master/include/api/allocator.h)&gt;

内存管理基类。

## 析构函数

```cpp
virtual ~Allocator()
```

析构函数。

## 公有成员函数

### Malloc

```cpp
virtual void *Malloc(size_t size)
```

内存分配。

- 参数

    - `size`: 要分配的内存大小，单位为Byte。

```cpp
virtual void *Malloc(size_t weight, size_t height, DataType type)
```

Image格式内存分配。

- 参数

    - `weight`: 要分配的Image格式内存的宽度。
    - `height`: 要分配的Image格式内存的高度。
    - `type`: 要分配的Image格式内存的数据类型。

### Free

```cpp
virtual void Free(void *ptr)
```

内存释放。

- 参数

    - `ptr`: 要释放的内存地址，该值由[Malloc](#malloc)分配。

### RefCount

```cpp
virtual int RefCount(void *ptr)
```

返回分配内存的引用计数。

- 参数

    - `ptr`: 要操作的内存地址，该值由[Malloc](#malloc)分配。

### SetRefCount

```cpp
virtual int SetRefCount(void *ptr, int ref_count)
```

设置分配内存的引用计数。

- 参数

    - `ptr`: 要操作的内存地址，该值由[Malloc](#malloc)分配。
    - `ref_count`: 引用计数值。

### DecRefCount

```cpp
virtual int DecRefCount(void *ptr, int ref_count)
```

分配的内存引用计数减一。

- 参数

    - `ptr`: 要操作的内存地址，该值由[Malloc](#malloc)分配。
    - `ref_count`: 引用计数值。

### IncRefCount

```cpp
virtual int IncRefCount(void *ptr, int ref_count)
```

分配的内存引用计数加一。

- 参数

    - `ptr`: 要操作的内存地址，该值由[Malloc](#malloc)分配。
    - `ref_count`: 引用计数值。

### Create

```cpp
static std::shared_ptr<Allocator> Create()
```

创建默认的内存分配器。

### Prepare

```cpp
virtual void *Prepare(void *ptr)
```

对分配的内存进行预处理。

- 参数

    - `ptr`: 要操作的内存地址，该值由[Malloc](#malloc)分配。

### MallocAlign

```cpp
virtual void *MallocAlign(size_t size, size_t aligned_size)
```

申请按指定字节数对齐的内存。该接口为内存接管钩子，追加在类定义末尾以保持二进制兼容。

返回地址必须按`aligned_size`对齐；框架会校验，返回`nullptr`或地址未对齐均视为分配失败。默认返回`nullptr`（表示不支持该请求），需要完整接管内存的Allocator必须重写本接口。

- 参数

    - `size`: 要分配的内存大小，单位为Byte。
    - `aligned_size`: 对齐字节数，框架传入的值保证为2的幂且不小于指针大小。

### FreeAlign

```cpp
virtual void FreeAlign(void *ptr)
```

释放由`MallocAlign`申请的内存，与`MallocAlign`成对使用。默认转调`Free`，适用于`posix_memalign`等可由`free`直接释放的实现；若对齐路径采用不同的所有权编码（例如超额分配，并将原始基址保存在返回指针之前），须同时重写本接口。

- 参数

    - `ptr`: 要释放的内存地址，该值由[MallocAlign](#mallocalign)分配。

## 保护的数据成员

### aligned_size_

内存对齐的字节数。默认值: `32` 。

# LWD 场景合并设计（single_instance / cloud_share / lwd_cluster）

> **评审请求**：批准将 `single_instance`、`cloud_share`、`lwd_cluster` 三个场景合并为一个 full-mesh 拓扑族——形状由 `edges`/`clouds` 列表结构派生，统一走 `instance_links`，scene 标签不再约束形状；`edge_share` 作为结构性例外保留。
> **改动面**：vllm 侧 `config/lwd/topology.py` 的 `_validate_scene()`（规则替换，约 20 行）；`tools/gen_lwd_topology.py`（发放条件从场景判断改为结构判断）；测试 4 个文件（`test_topology.py` 新增 3 组用例、`sample_topologies.py` 夹具对齐、`test_generator.py` 输入适配、`test_lwd_frontend_routing.py` 夹具补 coordination）；vllm-ascend 侧仅文档与注释（`quick_start.md`、三个 Model_Tutorials、一处测试注释）。**运行时代码零改动**。
> **主要风险**：行为等价性依赖"标签无运行时消费"这一审计结论（见 §1.2）；存量兼容依赖枚举值保留（digest 不变）。
> **怎么验**：`tests/config/lwd` 237 通过（13 个失败为存量环境问题，HEAD 同样失败）；生成器端到端验证三种形状；`test_lwd_frontend_routing.py` 夹具以免 torch 方式独立验证四种形状全部通过校验。
> **未决**：2 处历史设计文档勘误是否补（见 §7）。
>
> 状态：已实现（PR 待创建）｜基线：vllm `6e3f6bd`、vllm-ascend `7f9a065`（均为 `main`）｜前置分析：三场景代码全仓审计（28 个 scene 引用点逐一归类）

## 1 背景

### 1.1 现状与问题

LWD 拓扑通过 `LwdDeployment.scene` 做场景枚举。合并前，`_validate_scene()` 对其中三个场景施加互斥的形状准入约束，判定依据是**按标签数边数/云数**：

| 场景 | 允许形状 | coordination |
|---|---|---|
| single_instance | 1 边 × 1 云 | 可选 |
| cloud_share | ≥2 边 × 1 云 | 强制 |
| lwd_cluster | ≥1 边 × ≥2 云 | 强制 |
| edge_share | N×N（N≥2）+ 一对一 links + 共享边 rank | — |

这组约束的问题：**三个形状是同一拓扑族的三个取值区间，不是三种运行时行为**。2E1C 和 2E2C 代码路径完全同构，却因标签不同被切分进不同入口；部署 1E2C 的用户必须知道"这叫 lwd_cluster"；从 1×1 扩容到 2×1 必须把 `scene: single_instance` 改成 `scene: cloud_share`。形状信息（几边几云）在 `edges`/`clouds` 列表里已经完整存在，标签是对同一信息的第二次编码——冗余编码必然与真实约束脱节，每个新特性都要做一次"场景名 × 功能"的适配决策。历史缺口"coordination 只允许 cloud_share、lwd_cluster 被禁止"（见 `vllm-ascend/docs/source/developer_guide/branch_diff_and_migration_plan_1101.md`）就是这种维护方式出错的实例。

### 1.2 关键证据：scene 只有两个消费点

全仓审计 `scene` 的全部读取点：

| 位置 | 判断什么 |
|---|---|
| `topology.py` `_validate_scene` | 三场景形状分支（消费点一） |
| `tools/gen_lwd_topology.py` | coordination 发放 + consumer_id + ID@IP（消费点二） |
| `topology.py` `_validate_ranks` / `_validate_control_ports`、`entry.py`、`api.py`、probe / scheduler / `lwd_parallel_groups` | **只判 edge_share** |
| vllm-ascend 数据面（`lwd_channels.py` 等） | **不读 scene** |

运行时三个场景走同一条展开路径——`LwdTopology.connections()`（`topology.py:710`）遍历 `instance_links`（三场景均为 full-mesh 集合），对本实例参与的每条 link × 每 DP 组合生成一个 `LwdDPConnection`，**不读 scene**。三个场景的输出只有数量差别：

| 场景 | 实例视角 | connections 返回 |
|---|---|---|
| single_instance 1×1 | 任意实例 | `[(e0,c0)]` |
| cloud_share 2×1 | 云 c0 | `[(e0,c0), (e1,c0)]` |
| lwd_cluster 1×2 | 边 e0 | `[(e0,c0), (e0,c1)]` |

cloud_share 的云和 lwd_cluster 的边拿到的列表结构完全一致。所有下游消费方（通道端点、调度账户、云引擎路由、握手会话）遍历这个列表逐条处理，没有一处代码询问场景名或列表长度。**这是合并的前提：既然 1 条连接和 N 条连接走同一段循环，按场景名限制形状不影响任何运行时行为——可删的只是准入规则，不是功能。**

## 2 设计

### 2.1 设计原则

**结构派生替代标签分类。** 配置层唯一保留的场景判断是 `edge_share`——它有真实的结构差异（共享边 rank 分配、一对一 links、attach-only API 进程、`entry.connections` 把所有逻辑边的连接聚合到一个物理引擎）。其余三个场景合并为一个 full-mesh 族：**统一走 `instance_links`**——校验与生成的一切连接结构从 links 集合出发，省略时由 schema 派生成 full-mesh。

**scene 枚举结构保留**，两个理由：其一，`edge_share` 有自己独立的一套运行时逻辑，必须继续靠 scene 区分；其二，scene 参与 canonical digest 哈希，保留取值使存量 YAML 原样解析、digest 不变，零迁移。标签从"决定校验规则的键"降级为"向后兼容的描述字段"。

### 2.2 校验规则（`_validate_scene`，topology.py:661）

合并后 full-mesh 族只剩三条规则：

1. **full-mesh links**：`set(instance_links)` 必须等于所有 (edge, cloud) 组合的集合。集合相等覆盖三类错误：缺边对、多余链接（含引用不存在的实例）、孤立实例。已知边界：重复链接因集合去重不在此拦截——重复项会进入 digest（排序不去重）并被 `connections()` 逐条展开，运行时重复建连报错。另由 `from_dict` 派生逻辑（topology.py:397-406）保证：省略 links 与显式写出全组合（任意顺序）产生相同 digest（canonical 哈希前 links 排序，topology.py:412-415）。
2. **coordination 结构强制**：`edge_count > 1 or cloud_count > 1`（即连接数 > 1）时，每个边/云实例必须有 enabled 的 coordination 块；1×1 保持可选。
3. **edge_share 例外保留**：数量对称（N×N，N≥2）、links 双射、共享边 rank（后者在 `_validate_ranks`）。

规则 2 对旧四场景行为完全等价：

| 场景 | 形状 | 旧规则 | 新规则 |
|---|---|---|---|
| single_instance | 1×1 | 不强制 | 1×1 → 不强制 |
| cloud_share | ≥2×1 | 强制 | E>1 → 强制 |
| lwd_cluster | ≥1×≥2 | 强制 | E>1 或 C>1 → 强制 |

报错信息随之去掉 scene 名（规则不再依赖标签）。

### 2.3 生成器实现（gen_lwd_topology.py）

生成器的输入本身是**结构参数**（机器清单），不是场景属性：`--edge-machines`、`--cloud-machines`、`--cloud-cards`（每实例卡数）、`--dp`。scene 在内部只回答一个问题：`shared = scene == "edge_share"`——此后所有分支只看 `shared`、`len(edges) > 1`、`len(clouds) > 1`。实现分四步：

**第一步：从输入算实例清单。** `_edge_instances` / `_cloud_instances` 把机器串解析成 `(id, ip, 卡数)` 列表，同时做输入端结构校验：多边必须 `ID@IP` 格式（`Multiple edge instances require --edge-machines ID@IP entries`）、cloud-cards 必须精确覆盖每个云实例、卡数能被 dp 整除、ID 不重复。这些检查把"实例清单是否良构"在生成任何内容之前问清楚。

**第二步：分配 rank 与端口。**

```python
edges = [_instance(identity, address,
                   [[0 if shared else identity] for _ in range(dp)])]
edge_rank_count = 1 if shared else len(edges)
```

edge_share：所有边复用 rank 0，`hccl_world_size` 只算 1 个边 rank。full-mesh 族：每边占自己的 rank（= identity），world = 边数 + 所有云卡数。云侧 rank 从 `edge_rank_count` 起连续分配；ctrl/coord 端口按主机推进——同地址的下一个实例端口基址 `+dp`，依据是 `_validate_control_ports` 的规则：端口可跨地址复用（命名空间独立），同地址 DP 必须不同端口。

**第三步：按与校验器相同的谓词发放 coordination。**

```python
if not shared and (len(edges) > 1 or len(clouds) > 1):
```

条件与 `_validate_scene` 的强制规则**逐字相同**，保证生成的输出按构造即合法。命中时：每边发 `{enabled, tenant_key_file, connect_timeout}`，多边再加 per-edge `consumer_id`（默认统一 "enterprise-a"，`--consumer-ids` 逐边指定并校验数量一致）；每云发 `{enabled, listen_host}`；每个 DP 由 `_instance` 生成 `coord_port` 和从地址派生的 `coord_url`，满足 `_validate_coordination` "启用后每个 DP 必须有 coord_port/coord_url"。edge_share 与 1×1 不命中；但用户给了 `--gateway-url` 时走 `elif` 补最小块 `{"enabled": True}`（gateway 校验要求所有实例 enabled coordination），两个特性可自由组合而不强迫单连接拓扑背完整 coordination 配置。

**第四步：links 省略与复核闭环。**

- edge_share：显式写一对一 links（哪条边配哪个云是部署决策，无法从结构推出）；
- full-mesh 族：**整个 `instance_links` 字段从结果里省略**，由 `from_dict` 派生。理由是单一事实源——full-mesh 的定义已在校验器里，生成器再写 E×C 条目等于第二份定义，规则改动时两处要同步；
- 最后 `_validate` 用 `runpy.run_path` 直接加载校验器源码执行 `LwdTopology.from_dict(raw)`——绕开 `import vllm`（避免拉起 torch/插件/设备后端），让每次生成在写出前过一遍**真实的运行时校验器**。

一句话总结：**输入是结构（机器清单），scene 只剩一个布尔（是否 edge_share），rank/端口/links/coordination 全部从结构计算，输出前用校验器复核**——生成器与校验器对"什么拓扑合法"持同一份定义，这是合并后规则只有一份、不会漂移的实现基础。

### 2.4 明确不动的部分与理由

| 部分 | 理由 |
|---|---|
| 运行时（entry/api/probe/scheduler/parallel_groups） | 只判 edge_share，三场景分支本来就不存在 |
| vllm-ascend 全部数据面 | 不读 scene |
| scene 枚举值 | edge_share 需要它；digest 兼容需要它（§2.1） |
| `_validate_ranks` / `_validate_coordination` / `_validate_control_ports` / host 布局校验 | 分支条件是 edge_share 或纯结构，从未按三场景分支 |

## 3 为什么这么设计

**为什么只动 `_validate_scene` 和生成器**：审计证明三场景标签全代码库只有这两个消费点（§1.2）。改动充分性——所有"按场景拒绝某形状"的规则集中在 `_validate_scene`，替换它即完成规则切换；改动必要性边界——运行时零改动，vllm-ascend 零改动。

**为什么统一走 instance_links**：`connections()` 展开点、通道端点、调度账户、路由全部以 link 派生的连接为原子。links 成为唯一连接定义后，"形状"退化为列表条目数，1×1 是 E×C=1 的特例，N×1 和 M×N 只是条目数不同——不需要任何分支就能覆盖全区间。

**为什么 coordination 用连接数派生**：运行时需要的不变量是"多连接时跨实例必须协调"，这条性质由连接数决定而与标签无关。派生后任何满足"E>1 或 C>1"的形状自动获得强制，不再出现"某形状漏配"的矩阵漏洞。

**为什么保留 edge_share**：它与 full-mesh 族的差异是结构性的——边实例共享同一 rank 分配、links 必须一对一而非 full-mesh、存在 attach-only API 进程、`entry.connections` 聚合所有逻辑边的连接到一个物理引擎。这些差异贯穿运行时多处分支，合并它需要改运行时行为，超出"消除冗余准入规则"的范围。

**为什么保留枚举值而不删除**：digest 校验保证部署两侧拓扑一致，scene 参与哈希；删枚举值会改变所有存量拓扑的 digest，两侧必须同时升级。保留取值、只收敛校验逻辑，零迁移成本。

## 4 价值

**对外（功能面）**

- 任意 E×C 形状直接可用，用户操作对象从"标签"变成 `edges`/`clouds` 列表条目数；扩容 = 编辑列表，不改字段、不换模板。
- 功能可用性由结构派生（多连接 ⇒ 强制 coordination），不再存在"某场景不支持某功能"的隐形矩阵。
- 能力上限（full mesh）在配置模型中直接可见，同一套 YAML 从 1 边 1 云扩到 M×N 不变结构。

**对内（维护面）**

- 新特性只对"连接"定义一次，不再做"场景名 × 功能"适配决策——历史上这类决策遗漏造成的缺口不会再出现。
- 校验规则从三个形状分支收敛为三条结构规则；测试矩阵从"场景 × DP 数 × host/device"收缩为"形状 × DP 数 × host/device"。
- 生成器与校验器共用同一谓词、同一份 full-mesh 定义，规则漂移在生成端即被 `_validate` 复核拦截。
- 配置层与运行时现实对齐：运行时早已按连接身份工作，标签是旧设计残留。

## 5 对以后的影响

1. **新形状即时可用**：E×C 任意组合（含此前必须选对标签的 1E2C、以及无标签对应形状的中间取值）都通过校验。后续新约束（如单边连接数上限）应挂在结构维度（连接数、rank 覆盖）而非场景标签上。
2. **新场景枚举值不再新增**：如未来出现真实结构差异（类似 edge_share 的共享形态），才允许新枚举值，且必须像 edge_share 一样在运行时存在对应分支。仅形状差异一律不建新场景。
3. **语义保留点**：多边拓扑的 per-edge `consumer_id`（租户隔离）由结构触发（边数 > 1），后续维护者不能把它重新绑定回场景名。
4. **digest 兼容承诺**：scene 枚举值与 full-mesh 族校验逻辑解耦后，未来调整 full-mesh 规则不再触碰 digest（scene 字段值不变）；只有删改枚举值才需要两侧同步升级。
5. **文档口径统一**：`quick_start.md` 已改为"单套 YAML + 扩容指引"；后续新文档统一按"形状 = 列表条目数"叙事。两处历史设计文档的过时引用待勘误（§7）。

## 6 验证

- `tests/config/lwd`：237 通过，13 失败——13 个在 HEAD（改动前）同样复现，均为存量环境问题（`test_entry` 的 mock 与主分支代码漂移、`test_probe_poll_budget_yaml_config` KeyError），与本次改动无关。
- 生成器端到端：lwd_cluster 多边正确输出 per-edge consumer_id；`--scene single_instance` + 2 边 1 云现在能生成并通过校验（旧规则拒绝）；1×1 单实例行为不变。
- `test_lwd_frontend_routing.py` 多连接夹具：以 conftest 的免 torch 挂载方式独立验证 edge_share 2×2、cloud_share 2×1、lwd_cluster 2×2、single_instance 1×1 四种形状全部通过 `LwdTopology.from_dict`。

## 7 未决

1. `docs/design/lwd_host_multi_edge_cloud.md:21` 引用旧 `topology.py:484-486` 的按场景形状约束，已过时，是否补勘误待定。
2. `docs/design/lwd_data_plane.md:63-66` 支持矩阵中 "`cloud_share`, `lwd_cluster` | Rejected" 行与当前代码不符（实现早已支持），是否补勘误待定。

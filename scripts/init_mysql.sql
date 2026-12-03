-- 企业 BI 示例库初始化脚本（含只读账号 agent_readonly）
CREATE DATABASE IF NOT EXISTS enterprise_bi
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_unicode_ci;

USE enterprise_bi;

-- 1. 部门表
CREATE TABLE IF NOT EXISTS departments (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '部门ID',
    name VARCHAR(64) NOT NULL COMMENT '部门名称',
    region VARCHAR(32) NOT NULL COMMENT '所属大区（华东/华南/华北/西南/总部）',
    annual_budget DECIMAL(14, 2) NOT NULL DEFAULT 0.00 COMMENT '年度预算（元）',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间'
) ENGINE=InnoDB COMMENT='企业组织部门信息表';

-- 2. 员工表
CREATE TABLE IF NOT EXISTS employees (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '员工ID',
    emp_no VARCHAR(32) NOT NULL UNIQUE COMMENT '工号',
    name VARCHAR(64) NOT NULL COMMENT '姓名',
    department_id INT NOT NULL COMMENT '所属部门ID',
    title VARCHAR(64) NOT NULL COMMENT '职位名称',
    hire_date DATE NOT NULL COMMENT '入职日期',
    status VARCHAR(16) NOT NULL DEFAULT 'active' COMMENT '在职状态（active/inactive）',
    CONSTRAINT fk_emp_dept FOREIGN KEY (department_id) REFERENCES departments(id)
) ENGINE=InnoDB COMMENT='员工花名册表';

-- 3. 产品表
CREATE TABLE IF NOT EXISTS products (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '产品ID',
    sku VARCHAR(32) NOT NULL UNIQUE COMMENT '产品编码',
    name VARCHAR(128) NOT NULL COMMENT '产品名称',
    category VARCHAR(64) NOT NULL COMMENT '产品线分类（风控平台/数据中台/AI助手/安全合规）',
    unit_price DECIMAL(12, 2) NOT NULL COMMENT '标准单价（元）'
) ENGINE=InnoDB COMMENT='企业软件与解决方案产品目录表';

-- 4. 销售订单表
CREATE TABLE IF NOT EXISTS sales_orders (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '订单ID',
    order_no VARCHAR(32) NOT NULL UNIQUE COMMENT '订单编号',
    order_date DATE NOT NULL COMMENT '签约日期',
    department_id INT NOT NULL COMMENT '负责部门ID',
    product_id INT NOT NULL COMMENT '产品ID',
    customer_name VARCHAR(128) NOT NULL COMMENT '客户名称',
    region VARCHAR(32) NOT NULL COMMENT '客户所在大区',
    quantity INT NOT NULL DEFAULT 1 COMMENT '购买套数',
    amount DECIMAL(14, 2) NOT NULL COMMENT '订单金额（元）',
    status VARCHAR(24) NOT NULL DEFAULT 'completed' COMMENT '订单状态（completed/pending/cancelled）',
    INDEX idx_order_date (order_date),
    INDEX idx_order_region (region),
    CONSTRAINT fk_order_dept FOREIGN KEY (department_id) REFERENCES departments(id),
    CONSTRAINT fk_order_product FOREIGN KEY (product_id) REFERENCES products(id)
) ENGINE=InnoDB COMMENT='企业销售签约订单明细表';

-- 5. 费用报销记录表
CREATE TABLE IF NOT EXISTS expense_records (
    id INT PRIMARY KEY AUTO_INCREMENT COMMENT '报销单ID',
    expense_date DATE NOT NULL COMMENT '费用发生日期',
    department_id INT NOT NULL COMMENT '所属部门ID',
    employee_id INT NOT NULL COMMENT '报销人ID',
    category VARCHAR(32) NOT NULL COMMENT '费用类型（差旅费/云资源/招待费/培训费/办公采购）',
    amount DECIMAL(12, 2) NOT NULL COMMENT '报销金额（元）',
    status VARCHAR(24) NOT NULL DEFAULT 'approved' COMMENT '审批状态（approved/pending/rejected）',
    INDEX idx_expense_date (expense_date),
    CONSTRAINT fk_exp_dept FOREIGN KEY (department_id) REFERENCES departments(id),
    CONSTRAINT fk_exp_emp FOREIGN KEY (employee_id) REFERENCES employees(id)
) ENGINE=InnoDB COMMENT='部门费用报销明细表';

-- 幂等示例数据
INSERT IGNORE INTO departments (id, name, region, annual_budget) VALUES
(1, '华东金融事业部', '华东', 8500000.00),
(2, '华南金融事业部', '华南', 7200000.00),
(3, '华北政企事业部', '华北', 6800000.00),
(4, '西南渠道事业部', '西南', 4500000.00),
(5, 'AI研发中心', '总部', 12000000.00);

INSERT IGNORE INTO employees (id, emp_no, name, department_id, title, hire_date, status) VALUES
(1, 'E1001', '张伟', 1, '高级解决方案架构师', '2021-03-15', 'active'),
(2, 'E1002', '李娜', 1, '大客户经理', '2022-06-01', 'active'),
(3, 'E1003', '王强', 2, '交付总监', '2020-08-20', 'active'),
(4, 'E1004', '陈敏', 3, '售前总监', '2021-11-10', 'active'),
(5, 'E1005', '赵磊', 4, '区域销售经理', '2023-02-14', 'active'),
(6, 'E1006', '周敏', 5, '首席算法专家', '2020-05-08', 'active');

INSERT IGNORE INTO products (id, sku, name, category, unit_price) VALUES
(1, 'PRD-RISK-01', '智慧风控决策引擎 v3', '风控平台', 1200000.00),
(2, 'PRD-DATA-01', '企业实时数据中台', '数据中台', 950000.00),
(3, 'PRD-AI-01', '企业知识库 AI Agent 套件', 'AI助手', 680000.00),
(4, 'PRD-SEC-01', '数据安全合规审计平台', '安全合规', 520000.00);

INSERT IGNORE INTO sales_orders (id, order_no, order_date, department_id, product_id, customer_name, region, quantity, amount, status) VALUES
(1,  'SO20250101', '2025-01-18', 1, 1, '华东银行股份有限公司', '华东', 2, 2400000.00, 'completed'),
(2,  'SO20250102', '2025-01-25', 2, 3, '华南农商银行', '华南', 1, 680000.00, 'completed'),
(3,  'SO20250201', '2025-02-14', 3, 2, '北方能源集团', '华北', 2, 1900000.00, 'completed'),
(4,  'SO20250202', '2025-02-22', 1, 3, '沪上证券', '华东', 2, 1360000.00, 'completed'),
(5,  'SO20250301', '2025-03-10', 2, 1, '华南农商银行', '华南', 2, 2350000.00, 'completed'),
(6,  'SO20250302', '2025-03-26', 4, 4, '蓉城数字政务', '西南', 2, 1040000.00, 'completed'),
(7,  'SO20250401', '2025-04-08', 1, 2, '长三角城商行联盟', '华东', 3, 2850000.00, 'completed'),
(8,  'SO20250402', '2025-04-19', 3, 3, '京津制造集团', '华北', 2, 1360000.00, 'completed'),
(9,  'SO20250501', '2025-05-12', 2, 2, '粤港澳金控集团', '华南', 2, 1900000.00, 'completed'),
(10, 'SO20250502', '2025-05-27', 4, 3, '天府银行', '西南', 2, 1360000.00, 'completed'),
(11, 'SO20250601', '2025-06-15', 1, 4, '华东银行股份有限公司', '华东', 3, 1560000.00, 'completed'),
(12, 'SO20250602', '2025-06-28', 3, 1, '首都城商行', '华北', 2, 2400000.00, 'completed');

INSERT IGNORE INTO expense_records (id, expense_date, department_id, employee_id, category, amount, status) VALUES
(1, '2025-01-20', 1, 1, '差旅费', 18500.00, 'approved'),
(2, '2025-02-11', 2, 3, '差旅费', 22400.00, 'approved'),
(3, '2025-03-05', 5, 6, '云资源', 145000.00, 'approved'),
(4, '2025-03-19', 3, 4, '招待费', 9800.00, 'approved'),
(5, '2025-04-15', 1, 2, '差旅费', 16200.00, 'approved'),
(6, '2025-05-09', 4, 5, '培训费', 12000.00, 'approved'),
(7, '2025-06-12', 5, 6, '云资源', 168000.00, 'approved'),
(8, '2025-06-21', 2, 3, '办公采购', 8600.00, 'approved');

-- 创建最小权限只读账号（仅允许 SELECT）
CREATE USER IF NOT EXISTS 'agent_readonly'@'%' IDENTIFIED BY 'agent_readonly_pwd';
GRANT SELECT ON enterprise_bi.* TO 'agent_readonly'@'%';
FLUSH PRIVILEGES;

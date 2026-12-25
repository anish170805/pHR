-- pHR synthetic seed data. Snapshot 2026-12-23. Run after schema.sql.
BEGIN;

INSERT INTO employees (employee_id, full_name, email, department, job_title, manager_id, access_role) VALUES
('E101','Meera Iyer','meera.iyer@acme.example','Operations','Chief Operating Officer',NULL,'employee'),
('E102','Rohan Verma','rohan.verma@acme.example','Engineering','Software Engineer','E104','employee'),
('E103','Priya Nair','priya.nair@acme.example','Engineering','Senior Software Engineer','E104','employee'),
('E104','Ananya Rao','ananya.rao@acme.example','Engineering','Engineering Manager','E101','employee'),
('E105','Kavya Menon','kavya.menon@acme.example','HR','HR Manager','E101','hr'),
('E106','Arjun Bhat','arjun.bhat@acme.example','HR','HR Executive','E105','hr'),
('E107','Vikram Sethi','vikram.sethi@acme.example','IT','IT Manager','E101','admin'),
('E108','Neha Kulkarni','neha.kulkarni@acme.example','IT','IT Support Engineer','E107','it'),
('E109','Imran Qureshi','imran.qureshi@acme.example','IT','System Administrator','E107','it'),
('E110','Sanjay Pillai','sanjay.pillai@acme.example','Finance','Finance Manager','E101','employee'),
('E111','Ritu Malhotra','ritu.malhotra@acme.example','Finance','Accountant','E110','employee'),
('E112','Devika Shah','devika.shah@acme.example','Sales','Sales Manager','E101','employee'),
('E113','Aditya Ghosh','aditya.ghosh@acme.example','Sales','Sales Executive','E112','employee'),
('E114','Farah Siddiqui','farah.siddiqui@acme.example','Sales','Account Executive','E112','employee'),
('E115','Manoj Reddy','manoj.reddy@acme.example','Operations','Operations Executive','E101','employee'),
('E116','Sneha Das','sneha.das@acme.example','Engineering','QA Engineer','E104','employee'),
('E117','Tarun Joshi','tarun.joshi@acme.example','Engineering','Associate Software Engineer','E104','employee'),
('E118','Lalit Chawla','lalit.chawla@acme.example','Finance','Financial Analyst','E110','employee'),
('E119','Nisha Bansal','nisha.bansal@acme.example','Engineering','Software Engineer','E104','employee'),
('E120','Karan Mehta','karan.mehta@acme.example','Engineering','DevOps Engineer','E104','employee'),
('E121','Pooja Hegde','pooja.hegde@acme.example','Engineering','Frontend Engineer','E104','employee'),
('E122','Rahul Saxena','rahul.saxena@acme.example','Engineering','Data Engineer','E104','employee'),
('E123','Isha Kapoor','isha.kapoor@acme.example','HR','Talent Acquisition Specialist','E105','hr'),
('E124','Deepak Yadav','deepak.yadav@acme.example','IT','Network Engineer','E107','it'),
('E125','Swati Mishra','swati.mishra@acme.example','Finance','Payroll Specialist','E110','employee'),
('E126','Nikhil Jain','nikhil.jain@acme.example','Finance','Accountant','E110','employee'),
('E127','Ayesha Khan','ayesha.khan@acme.example','Sales','Sales Executive','E112','employee'),
('E128','Gaurav Pandey','gaurav.pandey@acme.example','Sales','Sales Executive','E112','employee'),
('E129','Lakshmi Subramanian','lakshmi.subramanian@acme.example','Operations','Operations Manager','E101','employee'),
('E130','Harsh Agarwal','harsh.agarwal@acme.example','Operations','Operations Executive','E129','employee');

-- Placeholder hashes: the seeder must replace them with Argon2id. E118 has left.
INSERT INTO user_credentials (employee_id, password_hash, is_active, updated_at)
SELECT employee_id, 'PLACEHOLDER_REPLACE_AT_SEED', employee_id <> 'E118', TIMESTAMP '2026-12-23 09:00:00'
FROM employees;

INSERT INTO leave_requests (request_id, employee_id, leave_type, start_date, end_date, days_requested, status, submitted_at)
SELECT ('c0000000-0000-4000-8000-' || lpad(v.n::text, 12, '0'))::uuid,
       v.emp, v.type, v.s::date, v.e::date, v.days, v.status, v.sub::timestamp
FROM (VALUES
(1,'E102','earned','2026-03-09','2026-03-11',3,'approved','2026-02-16 10:00'),
(2,'E102','casual','2026-05-14','2026-05-14',1,'approved','2026-05-08 10:00'),
(3,'E102','sick','2026-07-20','2026-07-21',2,'approved','2026-07-22 10:00'),
(4,'E102','earned','2026-09-07','2026-09-08',2,'rejected','2026-08-24 10:00'),
(5,'E102','casual','2026-11-06','2026-11-06',1,'cancelled','2026-10-28 10:00'),
(6,'E102','earned','2026-12-28','2026-12-31',4,'pending','2026-12-07 10:00'),
(7,'E103','earned','2026-04-13','2026-04-17',5,'approved','2026-03-23 10:00'),
(8,'E103','sick','2026-08-10','2026-08-10',0.5,'approved','2026-08-11 10:00'),
(9,'E103','casual','2026-12-24','2026-12-24',1,'pending','2026-12-18 10:00'),
(10,'E104','earned','2026-06-08','2026-06-16',7,'approved','2026-05-04 10:00'),
(11,'E105','casual','2026-02-19','2026-02-20',2,'approved','2026-02-12 10:00'),
(12,'E106','sick','2026-09-14','2026-09-16',3,'approved','2026-09-17 10:00'),
(13,'E107','earned','2026-10-12','2026-10-13',2,'approved','2026-09-28 10:00'),
(14,'E108','casual','2026-03-24','2026-03-24',1,'rejected','2026-03-18 10:00'),
(15,'E108','sick','2026-11-23','2026-11-23',1,'approved','2026-11-24 10:00'),
(16,'E109','earned','2026-12-29','2026-12-30',2,'pending','2026-12-15 10:00'),
(17,'E110','earned','2026-05-25','2026-05-29',5,'approved','2026-05-04 10:00'),
(18,'E111','casual','2026-07-02','2026-07-03',2,'approved','2026-06-26 10:00'),
(19,'E111','earned','2026-11-16','2026-11-18',3,'cancelled','2026-10-26 10:00'),
(20,'E112','sick','2026-01-12','2026-01-13',2,'approved','2026-01-14 10:00'),
(21,'E113','sick','2026-12-10','2026-12-10',1,'approved','2026-12-11 10:00'),
(22,'E113','earned','2026-12-21','2026-12-22',2,'rejected','2026-12-07 10:00'),
(23,'E114','earned','2026-08-03','2026-08-05',3,'approved','2026-07-17 10:00'),
(24,'E114','casual','2026-12-31','2026-12-31',1,'pending','2026-12-21 10:00'),
(25,'E115','casual','2026-04-06','2026-04-06',0.5,'approved','2026-04-01 10:00'),
(26,'E115','earned','2026-09-21','2026-09-22',2,'cancelled','2026-09-07 10:00'),
(27,'E116','casual','2026-11-12','2026-11-13',2,'approved','2026-11-05 10:00'),
(28,'E116','sick','2026-12-23','2026-12-23',1,'pending','2026-12-23 09:00'),
(29,'E117','sick','2026-12-03','2026-12-03',1,'approved','2026-12-04 10:00'),
(30,'E118','earned','2026-05-11','2026-05-13',3,'approved','2026-04-24 10:00'),
(31,'E101','earned','2026-07-06','2026-07-08',3,'approved','2026-06-15 10:00'),
(32,'E119','casual','2026-03-12','2026-03-12',1,'approved','2026-03-05 10:00'),
(33,'E121','sick','2026-06-16','2026-06-17',2,'approved','2026-06-18 10:00'),
(34,'E123','earned','2026-12-28','2026-12-30',3,'pending','2026-12-08 10:00'),
(35,'E125','earned','2026-08-10','2026-08-12',3,'approved','2026-07-24 10:00'),
(36,'E127','casual','2026-10-15','2026-10-15',1,'rejected','2026-10-09 10:00'),
(37,'E129','sick','2026-11-03','2026-11-03',0.5,'approved','2026-11-04 10:00')
) AS v(n, emp, type, s, e, days, status, sub);

-- used_days and pending_days are derived from the requests above.
INSERT INTO leave_balances (id, employee_id, leave_type, leave_year, total_days, used_days, pending_days)
SELECT md5(a.emp || t.type || '2026')::uuid, a.emp, t.type, 2026, t.total,
       COALESCE(SUM(r.days_requested) FILTER (WHERE r.status = 'approved'), 0),
       COALESCE(SUM(r.days_requested) FILTER (WHERE r.status = 'pending'), 0)
FROM (VALUES
('E101',48,6,12),('E102',24,6,12),('E103',27,6,12),('E104',30,6,12),('E105',28,6,12),
('E106',22,6,12),('E107',33,6,12),('E108',21,6,12),('E109',25,6,12),('E110',38,6,12),
('E111',23,6,12),('E112',29,6,12),('E113',20,6,12),('E114',22,6,12),('E115',26,6,12),
('E116',6,2,4),('E117',3,1,2),('E118',14,3,6),('E119',21,6,12),('E120',24,6,12),
('E121',19,6,12),('E122',26,6,12),('E123',23,6,12),('E124',18,6,12),('E125',31,6,12),
('E126',20,6,12),('E127',22,6,12),('E128',25,6,12),('E129',35,6,12),('E130',18,6,12)
) AS a(emp, el, cl, sl)
CROSS JOIN LATERAL (VALUES ('earned', a.el), ('casual', a.cl), ('sick', a.sl)) AS t(type, total)
LEFT JOIN leave_requests r ON r.employee_id = a.emp AND r.leave_type = t.type
    AND EXTRACT(YEAR FROM r.start_date) = 2026
GROUP BY a.emp, t.type, t.total;

COMMIT;

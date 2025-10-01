#install.packages("pROC")
library(pROC)
# 导入数据
data<- read.csv('/Users/peter/Desktop/副本验证别人模型 验证集数据 1.csv',encoding="UTF-8")
ROC<- roc(data$TWL.0.25, data$RM.model.pre)
auc(ROC)#线下面积
ci(auc(ROC),method="bootstrap", boot.n=1000)#95%可信区间
# 绘制roc曲线
plot(ROC,type="s",col="navy blue",lty=1,xlab="1-specificities",ylab = "sensitivities",lwd=2)
legend(0.55,0.35,
       c("AUC=0.8427(0.7736-0.9117)"),#根据AUC计算结果得出
       lty=c(1),
       lwd=c(2),
       col=c("navy blue"),
       bty="n")#"o"加边框

ROC<- roc(data$TWL.0.25, data$Wfd.model)
auc(ROC)#线下面积
ci(auc(ROC),method="bootstrap", boot.n=1000)#95%可信区间


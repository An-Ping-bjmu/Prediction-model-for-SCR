#IDI,NRI的计算 （相对的）
#install.packages("PredictABEL")
#install.packages("XML")
#install.packages("mada")
library(PredictABEL)
data<- read.csv('/Users/peter/Desktop/csv/NRI_data.csv',header = TRUE,na.strings = "")
cOutcome<- 2 #设置结局变量（在data第几列）
cutoff <- c(0, 0.314 , 1) #设置cut off 值，只有NDI需要
p.XGB =data$XGB.model
p.doctor=data$Experts

reclassification(data=data, 
                 cOutcome=2,
                 predrisk1=p.doctor, 
                 predrisk2=p.XGB, 
                 cutoff)

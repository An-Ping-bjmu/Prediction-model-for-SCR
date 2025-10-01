# 加载必要的包
library(fmsb)
library(cols4all)
library(ggplot2)

# 读取数据
dt <- read.csv('/Users/peter/Desktop/csv/Significant SCR_Radar_data.csv', header = TRUE, row.names = 1, check.names = FALSE)

# 设置数据范围，以确保所有数据都在0到1之间
df <- rbind(rep(1,8), rep(0,8), dt)

# 设置图形布局
layout(matrix(c(1, 2, 3, 4, 5, 5, 6, 6), 3, 2, byrow = TRUE))

radarchart(df[c(1:3,4),],
           seg=5,
           axistype=1,
           pcol=c("#11436e","#4e771c"),
           pfcol=alpha(c("#11436e","#4e771c"), 0.5),
           plwd=3,
           plty=1,
           cglcol='grey',
           cglty=1,
           axislabcol='black',
           caxislabels=seq(0,1,0.2),
           cglwd=1,
           calcex=1,
           vlcex=1)

radarchart(df[c(1:3,5),],
           seg=5,
           axistype=1,
           pcol=c("#11436e","#de7c10"),
           pfcol=alpha(c("#11436e","#de7c10"), 0.5),
           plwd=3,
           plty=1,
           cglcol='grey',
           cglty=1,
           axislabcol='black',
           caxislabels=seq(0,1,0.2),
           cglwd=1,
           calcex=1,
           vlcex=1)

radarchart(df[c(1:3,6),],
           seg=5,
           axistype=1,
           pcol=c("#11436e","#be172a"),
           pfcol=alpha(c("#11436e","#be172a"), 0.5),
           plwd=3,
           plty=1,
           cglcol='grey',
           cglty=1,
           axislabcol='black',
           caxislabels=seq(0,1,0.2),
           cglwd=1,
           calcex=1,
           vlcex=1)

radarchart(df, # 注意这个雷达图包含了所有数据
           seg=5,
           axistype=1,
           pcol=c("#11436e","#4e771c","#de7c10","#be172a"),
           plwd=3,
           plty=1,
           cglcol='grey',
           cglty=1,
           axislabcol='black',
           caxislabels=seq(0.0,1.0,0.2),
           cglwd=1,
           calcex=1,
           vlcex=1)


# 绘制图例
par(mar=c(3, 0, 3, 0))  # 调整边界
plot.new()  # 创建一个新的图形界面
legend("center", legend=rownames(df[-c(1,2),]), bty="n", pch=20, col=c("#11436e","#4e771c","#de7c10","#be172a"), text.col="black", cex=1, pt.cex=2, horiz=TRUE)
